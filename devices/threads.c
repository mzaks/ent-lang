// The threads of a program built with --parallel (and not with
// --threads=openmp): what the
// compiled program calls for a loop on many threads (the OpenMP runtime's
// entry points, which the compiler's lowering still names), done by a pool
// of our own in place of libomp.
//
// What is different from OpenMP's, and why:
//
// A parallel loop is cut in pieces (as many as threads are asked to it),
// and a piece is not any thread's: a thread takes the one of its own number
// first, if it is still there (the rows it had the last time, which are
// often in its cache yet), and then whichever is left. A loop that takes
// long is cut finer, several pieces a thread, next to each other: cores
// are not all as fast, nor are all rows as much work, and a thread that
// is done with its own takes what is left of the others'.
// The thread that began the loop takes pieces at once and never waits for
// another to arrive; when no piece is left it waits only for those being
// worked on. So a loop of a few microseconds is done by the one thread
// before the others have seen it, where OpenMP has every thread of the
// team come, take its share and meet at the end.
//
// And how many threads are asked to a loop is found as the program
// runs: each loop (by its outlined function) is tried on all threads, 8,
// 4, 2 and 1 (down while fewer are not much slower), timed from its beginning to the beginning of
// the next loop on threads (so with what the program does on one thread
// after it, which a loop that leaves its rows in other cores' caches
// makes slower), and then runs on the number that was fastest (on one it
// is called as it stands; nothing shared is written), now and then on
// another. ENT_THREADS_PROFILE=file, where the program runs: what its
// loops ran on most is written there, and `ent build --tune file`
// builds the program with those numbers, nothing tried. ENT_THREADS_ARM=n: every loop on n.
//
// What the program computes is the same whichever thread takes which
// piece, and with any number of pieces: the compiler's parallel loops
// write each row on one piece, keep what is sent on lists of slices read
// in the slices' order (devices/sends.c), and reduce only whole numbers
// by sums.
//
// A thread without work looks for more for KMP_BLOCKTIME milliseconds
// (what tools/ent sets: 5, on a Mac 1, or 0), then sleeps; OMP_NUM_THREADS and
// OMP_PLACES ("{0},{1},..", a CPU each, as tools/ent writes it) say how
// many and where, as for OpenMP.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __linux__
#include <sched.h>
#endif
#ifdef _WIN32
#include <malloc.h>
#else
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define ENT_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define ENT_PAUSE() __asm__ __volatile__("yield")
#else
#define ENT_PAUSE() ((void)0)
#endif

typedef void (*ent_micro)(int32_t *, int32_t *, void *);

#define ENT_THREADS_MOST 1024
#define ENT_LOOPS 4
#define ENT_SITES 4096
// (A loop that took so many microseconds the last times is cut in so many
// pieces a thread.)
#define ENT_LONG 200
#define ENT_FINER 8

static int64_t ent_clock(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
}
// The time, in ticks: the processor's count where it has one (a loop is
// timed twice each time it runs, and the clock takes three times as
// long to read), nanoseconds otherwise; ent_ticks_ms of them a
// millisecond: about, as the threads start, and measured once the program
// has run for two milliseconds more (ent_ticks_measured).
#if defined(__x86_64__)
static _Atomic int64_t ent_ticks_ms = 3000000;
#else
static _Atomic int64_t ent_ticks_ms = 1000000;
#endif
static int64_t ent_now(void) {
#if defined(__x86_64__)
  return (int64_t)__rdtsc();
#else
  return ent_clock();
#endif
}

static int64_t ent_first_clock, ent_first_ticks;
static int ent_measured = 0;
static void ent_ticks_measured(void) {
#if defined(__x86_64__)
  if (ent_measured) return;
  int64_t clock = ent_clock() - ent_first_clock;
  if (clock < 2000000) return;
  int64_t ticks = (int64_t)((double)(ent_now() - ent_first_ticks) * 1e6 / clock);
  atomic_store(&ent_ticks_ms, ticks < 1 ? 1 : ticks);
#endif
  ent_measured = 1;
}

// The loop being run on many threads: one at a time. `epoch` is odd while
// it is open; a thread counts itself in (`inside`) before it takes a piece
// and looks at the epoch again, so the one that began the loop, having
// closed it, knows when the last has left.
typedef struct {
  _Alignas(64) _Atomic uint64_t epoch;
  _Atomic int32_t asked;       // threads asked to it (workers below this)
  int32_t pieces, each;        // so many, and how many of them a thread's
  ent_micro body;
  void *given;
  _Alignas(64) _Atomic int32_t next;  // the next piece to look at
  _Alignas(64) _Atomic int32_t inside;
  _Atomic int64_t work;        // the pieces' time together, ns
  // (A loop that deals its turns out as they are asked for,
  // __kmpc_dispatch_*: where it is, for all its pieces.)
  struct {
    _Alignas(64) _Atomic int32_t made;  // 0 no, 1 being made, 2 made
    uint64_t upper, chunk;
    _Alignas(64) _Atomic uint64_t at;
  } dealt[ENT_LOOPS];
} ent_region;

static ent_region ent_shared_region;
// In which loop (its epoch) each piece was taken last: who puts the epoch
// there first has the piece.
static struct {
  _Alignas(64) _Atomic uint64_t epoch;
} ent_taken[ENT_THREADS_MOST];
static pthread_mutex_t ent_pool_lock = PTHREAD_MUTEX_INITIALIZER;
// (Where each thread sleeps: one asked to a loop is woken by itself, the
// others are left asleep.)
typedef struct {
  _Alignas(64) pthread_mutex_t lock;
  pthread_cond_t woken;
  _Atomic int32_t asleep;
} ent_bed;
static ent_bed *ent_beds;
static _Atomic int32_t ent_sleepers;
static _Atomic int ent_reduce_lock;
static int ent_threads = 0;  // 0: not started
static int ent_threads_set = 0;
static int64_t ent_blocktime = 5;  // milliseconds
static int64_t ent_plain_from, ent_plain_to;
static int ent_flip_of = 2, ent_flip_is;
static int ent_flip;  // ENT_THREADS_FLIP: 1 plain and all in turn, 2 every number in turn
static int ent_forced = -1;  // ENT_THREADS_ARM: every loop on that number
static int ent_say = 0;

// (What a thread is at: which piece of how many, and how many loops of
// the piece dealt their turns out so far. `pieces` 0: not in a loop.)
typedef struct {
  int32_t number, piece, pieces, dealt;
} ent_at;
static _Thread_local ent_at ent_mine;

// What a loop took the last times, by its function: on each number of
// threads tried (ent_arms: 1, 2, 4, 8 and all), from its beginning to its
// end, and its pieces' work together.
#define ENT_ARMS 5
typedef struct {
  ent_micro body;
  int64_t took[ENT_ARMS], tried[ENT_ARMS], spent[ENT_ARMS];
  // (At which of its calls each was timed last, and how many calls old
  // its time must be before it is tried again for looking better.)
  int64_t when[ENT_ARMS], wait[ENT_ARMS];
  int64_t work, calls, shared;
  int chosen;  // the number it runs on, from 1 (0: none yet)
  int fixed;   // or the one a profile gave it, from 1 (0: none)
} ent_site;
static ent_site ent_sites[ENT_SITES];
static int ent_arms[ENT_ARMS], ent_arm_count;

static ent_site *ent_before;
static int ent_before_arm, ent_before_alone;
static int64_t ent_before_began;

// The numbers of threads a profile of the program gave its loops, those
// with numbers (ent_loop_many's): pairs of a loop and its threads (0:
// all), ended by -1; what `ent build --tune` puts in the program from a
// file a run wrote (ENT_THREADS_PROFILE). None unless built so.
__attribute__((weak)) const int *ent_threads_tuned(void) { return 0; }

static ent_site *ent_site_of(ent_micro body) {
  uint64_t at = ((uintptr_t)body * 0x9E3779B97F4A7C15ull) >> 52;
  for (int tried = 0; tried < ENT_SITES; tried++) {
    ent_site *site = &ent_sites[(at + tried) & (ENT_SITES - 1)];
    if (site->body == body) return site;
    if (!site->body) {
      site->body = body;
      const int *tuned = (uintptr_t)body & 1 ? ent_threads_tuned() : 0;
      for (; tuned && tuned[0] >= 0; tuned += 2) {
        if ((uintptr_t)(2 * (int64_t)tuned[0] + 1) != (uintptr_t)body) continue;
        // (The most threads there are that are no more than it had.)
        int arm = ent_arm_count - 1;
        while (tuned[1] > 0 && arm > 0 && ent_arms[arm] > tuned[1]) arm--;
        site->fixed = arm + 1;
        break;
      }
      return site;
    }
  }
  return 0;
}

// (`epoch`: that of the loop the thread counted itself in for. Not read
// again here: the loop may be closed by now, all its pieces taken, and
// with another epoch they would look free.)
static void ent_pieces_taken(ent_region *region, uint64_t epoch) {
  ent_at before = ent_mine;
  for (int32_t own = 0;; own++) {
    int32_t piece = own < region->each ? before.number * region->each + own
                                       : atomic_fetch_add(&region->next, 1);
    if (piece >= region->pieces) {
      if (own < region->each) continue;
      break;
    }
    _Atomic uint64_t *taken = &ent_taken[piece].epoch;
    if (atomic_load_explicit(taken, memory_order_relaxed) == epoch ||
        atomic_exchange(taken, epoch) == epoch)
      continue;
    ent_mine.piece = piece;
    ent_mine.pieces = region->pieces;
    ent_mine.dealt = 0;
    int32_t number = before.number, zero = 0;
    int64_t began = ent_now();
    region->body(&number, &zero, region->given);
    atomic_fetch_add(&region->work, ent_now() - began);
  }
  ent_mine = before;
}

static void *ent_worker(void *given) {
  int number = (int)(intptr_t)given;
  ent_mine.number = number;
  ent_region *region = &ent_shared_region;
  uint64_t seen = 0;
  int64_t idle_since = ent_now();
  int turns = 0;
  for (;;) {
    uint64_t epoch = atomic_load_explicit(&region->epoch, memory_order_acquire);
    if ((epoch & 1) && epoch != seen) {
      seen = epoch;
      if (number < atomic_load(&region->asked)) {
        atomic_fetch_add(&region->inside, 1);
        if (atomic_load(&region->epoch) == epoch) ent_pieces_taken(region, epoch);
        // (The last one out wakes the one that began the loop, if it
        // went to sleep over it.)
        if (atomic_fetch_sub(&region->inside, 1) == 1 &&
            atomic_load(&ent_beds[0].asleep)) {
          pthread_mutex_lock(&ent_beds[0].lock);
          pthread_cond_signal(&ent_beds[0].woken);
          pthread_mutex_unlock(&ent_beds[0].lock);
        }
        idle_since = ent_now();
        turns = 0;
        continue;
      }
    }
    ENT_PAUSE();
    if (++turns < 64) continue;
    turns = 0;
    if (ent_now() - idle_since < ent_blocktime * ent_ticks_ms) continue;
    // Asleep until a loop that wants the sleepers begins.
    ent_bed *bed = &ent_beds[number];
    pthread_mutex_lock(&bed->lock);
    atomic_store(&bed->asleep, 1);
    atomic_fetch_add(&ent_sleepers, 1);
    for (;;) {
      uint64_t now = atomic_load(&region->epoch);
      if ((now & 1) && now != seen && number < atomic_load(&region->asked)) break;
      pthread_cond_wait(&bed->woken, &bed->lock);
    }
    atomic_fetch_sub(&ent_sleepers, 1);
    atomic_store(&bed->asleep, 0);
    pthread_mutex_unlock(&bed->lock);
    idle_since = ent_now();
  }
  return 0;
}

// What the loops with numbers ran on most, for `ent build --tune`:
// a line a loop, its number, its threads (0: all), how often it ran; and
// how often the loops without numbers ran, which a profile does not hold.
static void ent_threads_written(void) {
  const char *path = getenv("ENT_THREADS_PROFILE");
  FILE *out = path ? fopen(path, "w") : 0;
  if (!out) return;
  fprintf(out, "ent threads profile 1\nthreads %d\n", ent_threads);
  int64_t others = 0;
  for (int at = 0; at < ENT_SITES; at++) {
    const ent_site *site = &ent_sites[at];
    if (!site->body) continue;
    if (!((uintptr_t)site->body & 1)) {
      others += site->calls;
      continue;
    }
    // (The number it ran on most often: the one it ended on is the one
    // for the end of the run, and a loop's work is not the same all
    // through it.)
    int arm = ent_arm_count - 1;
    for (int at = ent_arm_count - 2; at >= 0; at--)
      if (site->tried[at] > site->tried[arm]) arm = at;
    if (site->fixed) arm = site->fixed - 1;
    fprintf(out, "loop %lld threads %d calls %lld\n",
            (long long)((uintptr_t)site->body / 2),
            arm == ent_arm_count - 1 ? 0 : ent_arms[arm], (long long)site->calls);
  }
  fprintf(out, "others %lld\n", (long long)others);
  fclose(out);
}

static void ent_threads_said(void) {
  if (!ent_say) return;
  ent_ticks_measured();
  int64_t on[ENT_ARMS] = {0}, spent[ENT_ARMS] = {0};
  for (int at = 0; at < ENT_SITES; at++)
    for (int arm = 0; ent_sites[at].body && arm < ent_arm_count; arm++) {
      on[arm] += ent_sites[at].tried[arm];
      spent[arm] += ent_sites[at].spent[arm];
    }
  fprintf(stderr, "ent threads: loops begun");
  for (int arm = 0; arm < ent_arm_count; arm++)
    fprintf(stderr, "%s on %d: %lld (%.3f s)", arm ? "," : "", ent_arms[arm],
            (long long)on[arm], spent[arm] / 1e3 / ent_ticks_ms);
  fprintf(stderr, "\n");
  // (ENT_THREADS_SAY=2: and each loop, how often it ran on each number and
  // how long it takes there, microseconds.)
  if (ent_say < 2) return;
  for (int at = 0; at < ENT_SITES; at++) {
    const ent_site *site = &ent_sites[at];
    if (!site->body) continue;
    int64_t all = 0;
    for (int arm = 0; arm < ent_arm_count; arm++) all += site->spent[arm];
    if (all < ent_ticks_ms) continue;
    fprintf(stderr, "ent threads: loop %lld, %.2f ms:",
            (uintptr_t)site->body & 1 ? (long long)((uintptr_t)site->body / 2) : -1ll,
            (double)all / ent_ticks_ms);
    for (int arm = 0; arm < ent_arm_count; arm++)
      if (site->tried[arm])
        fprintf(stderr, "  %d%s %lldx %.1f", ent_arms[arm],
                site->chosen == arm + 1 ? "*" : "", (long long)site->tried[arm],
                site->took[arm] * 1e3 / ent_ticks_ms);
    fprintf(stderr, "\n");
  }
}

static void ent_threads_started(void) {
  ent_first_clock = ent_clock();
  ent_first_ticks = ent_now();
  const char *said = getenv("OMP_NUM_THREADS");
  int count = ent_threads_set ? ent_threads_set : said ? atoi(said) : 0;
  if (count <= 0) {
#ifdef __linux__
    cpu_set_t mask;
    count = sched_getaffinity(0, sizeof mask, &mask) == 0 ? CPU_COUNT(&mask) : 1;
#elif defined(_WIN32)
    count = pthread_num_processors_np();
#else
    count = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (count < 1) count = 1;
  }
  if (count > ENT_THREADS_MOST) count = ENT_THREADS_MOST;
  const char *wait = getenv("KMP_BLOCKTIME");
  if (getenv("OMP_WAIT_POLICY") && !strcmp(getenv("OMP_WAIT_POLICY"), "passive"))
    ent_blocktime = 0;
  else if (wait)
    ent_blocktime = !strcmp(wait, "infinite") ? INT64_MAX / 100000000
                                              : (int64_t)atoi(wait);
  ent_say = getenv("ENT_THREADS_SAY") ? 1 : 0;
  if (ent_say && atoi(getenv("ENT_THREADS_SAY")) == 2) ent_say = 2;
  if (getenv("ENT_THREADS_FLIP"))
    sscanf(getenv("ENT_THREADS_FLIP"), "%d,%d,%d", &ent_flip, &ent_flip_of,
           &ent_flip_is);
  if (getenv("ENT_THREADS_PLAIN"))
    sscanf(getenv("ENT_THREADS_PLAIN"), "%lld,%lld", (long long *)&ent_plain_from,
           (long long *)&ent_plain_to);
  if (ent_say) atexit(ent_threads_said);
  if (getenv("ENT_THREADS_PROFILE")) atexit(ent_threads_written);
  // The CPUs, one a thread, of OMP_PLACES as tools/ent writes it.
  int cpus[ENT_THREADS_MOST], known = 0;
  const char *places = getenv("OMP_PLACES");
  if (places && places[0] == '{') {
    for (const char *at = places; *at && known < ENT_THREADS_MOST; at++)
      if (*at == '{') cpus[known++] = atoi(at + 1);
  }
  ent_threads = count;
#ifdef _WIN32
  ent_beds = _aligned_malloc((size_t)count * sizeof(ent_bed), 64);
#else
  ent_beds = aligned_alloc(64, (size_t)count * sizeof(ent_bed));
#endif
  for (int number = 0; number < count; number++) {
    pthread_mutex_init(&ent_beds[number].lock, 0);
    pthread_cond_init(&ent_beds[number].woken, 0);
    atomic_store(&ent_beds[number].asleep, 0);
  }
  for (int threads = 1; threads < count && ent_arm_count < ENT_ARMS - 1;
       threads *= 2)
    ent_arms[ent_arm_count++] = threads;
  ent_arms[ent_arm_count++] = count;
  if (getenv("ENT_THREADS_ARM")) {
    int wanted = atoi(getenv("ENT_THREADS_ARM"));
    ent_forced = 0;
    for (int at = 0; at < ent_arm_count; at++)
      if (ent_arms[at] <= wanted) ent_forced = at;
  }
#ifdef __linux__
  if (known >= count) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpus[0], &one);
    pthread_setaffinity_np(pthread_self(), sizeof one, &one);
  }
#endif
  for (int number = 1; number < count; number++) {
    pthread_t thread;
    pthread_attr_t how;
    pthread_attr_init(&how);
    pthread_attr_setstacksize(&how, 64u << 20);
    if (pthread_create(&thread, &how, ent_worker, (void *)(intptr_t)number) != 0) {
      ent_threads = number;
      break;
    }
#ifdef __linux__
    if (known >= count) {
      cpu_set_t one;
      CPU_ZERO(&one);
      CPU_SET(cpus[number], &one);
      pthread_setaffinity_np(thread, sizeof one, &one);
    }
#endif
    pthread_detach(thread);
  }
}

// (The loop before this one took, on the threads it had, until now: with
// what the program did on one thread after it, which is slower where the
// loop's rows are left in other cores' caches.)
static void ent_before_noted(int64_t now) {
  ent_ticks_measured();
  if (!ent_before) return;
  ent_site *site = ent_before;
  int arm = ent_before_arm;
  int64_t took = now - ent_before_began;
  // (A time can only be longer than what the loop takes, the machine
  // doing something else meanwhile, and the first on all threads has
  // their waking in it: the second replaces the first where it is less,
  // one below what is known counts for half, one above for an eighth. But
  // what is known from long ago says nothing of the loop as it is now:
  // the new time replaces it, or it would go on looking good, and new.)
  int64_t known = site->took[arm];
  int old = site->tried[arm] && site->calls - site->when[arm] > 16;
  site->took[arm] = !site->tried[arm] || old                   ? took
                    : site->tried[arm] == 1 && took < known    ? took
                    : took < known                             ? (known + took) / 2
                                                               : (known * 7 + took) / 8;
  site->tried[arm]++;
  site->when[arm] = site->calls;
  site->spent[arm] += took;
  // (One the program ran itself, ent_loop_many: its work is all it took.)
  if (ent_before_alone)
    site->work = site->calls == 1 ? took : (site->work * 7 + took) / 8;
  ent_before = 0;
}

// How many threads (which of ent_arms): all the first time; then fewer,
// each number once (and only where the loop's work on them would not take
// many times what it took on the best so far: a loop of seconds is not
// tried on one), then the number it was fastest on, and every 64th time
// another, since loops change.
static int ent_arm_of(ent_site *site) {
  if (ent_forced >= 0) return ent_forced;
  if (site && site->fixed) return site->fixed - 1;
  if (ent_flip == 1 && site) return site->calls & 1 ? 0 : ent_arm_count - 1;
  if (ent_flip == 2 && site) return (int)(site->calls % ent_arm_count);
  if (ent_flip == 3 && site) return 1 + (int)(site->calls % (ent_arm_count - 1));
  int arm = ent_arm_count - 1;
  if (!site) return arm;
  int best = -1;
  for (int at = 0; at < ent_arm_count; at++)
    if (site->tried[at] && (best < 0 || site->took[at] < site->took[best]))
      best = at;
  if (best < 0) return arm;
  // (All threads once more, the first time having had their waking in it:
  // before fewer are tried, which would look good beside that.)
  if (site->tried[ent_arm_count - 1] == 1 && site->calls == 1) return arm;
  // (Another number than the one it runs on only where that takes a tenth
  // less: what is within that is the times' noise, a loop's work not
  // being the same each time.)
  int held = site->chosen ? site->chosen - 1 : ent_arm_count - 1;
  if (best != held && site->tried[held]) {
    if (site->took[best] > site->took[held] - site->took[held] / 10) {
      best = held;
    } else if (site->calls - site->when[best] > 4) {
      // (And only by a time as new as its own: a loop whose work grows
      // as the program runs took less on any number it was tried on
      // long ago. An old time that looks better is taken anew, after 16
      // calls the first time and twice as many each time after, up to
      // 256, until it was better.)
      if (!site->wait[best]) site->wait[best] = 16;
      if (site->calls - site->when[best] >= site->wait[best]) {
        if (site->wait[best] < 256) site->wait[best] *= 2;
        return best;
      }
      best = held;
    }
  }
  if (best != held) site->wait[best] = 0;
  site->chosen = best + 1;
  arm = best;
  // (From all down, each once, as long as the one before was not slower
  // than the best by a tenth: a loop that wants all its threads is not
  // tried on one. And not where the loop's work on so few would take
  // twice as long, for a loop of more than 50 microseconds.)
  for (int at = ent_arm_count - 2; at >= 0 && site->tried[at + 1]; at--) {
    if (site->took[at + 1] > site->took[best] + site->took[best] / 10) break;
    if (!site->tried[at]) {
      if (site->took[best] < ent_ticks_ms / 20 ||
          site->work / ent_arms[at] < 2 * site->took[best])
        return at;
      break;
    }
  }
  // (Another number now and then, since loops change: every 64th time at
  // first, every 1024th once the loop has run some thousand times; of a
  // loop of more than 50 microseconds only one its work would not take
  // twice as long on.)
  int64_t every = site->calls < 4096 ? 64 : 1024;
  if (site->calls % every == 0) {
    int other = (int)(site->calls / every % ent_arm_count);
    if (site->took[best] < ent_ticks_ms / 20 ||
        site->work / ent_arms[other] < 2 * site->took[best])
      arm = other;
  }
  return arm;
}

// (What ent_loop_many chose for the loop this thread begins next.)
static _Thread_local int ent_query_arm = -1;

// Asked by the program before a loop it has two ways (LowerToLoops,
// own-threads: on many threads, what it sends kept on lists; or as a
// plain loop, what it sends put where it goes, which is the same in the
// end and less work): whether to take the first (1). `site` is the
// loop's number in the program. The choice is the one above; on one
// thread the program runs the plain loop itself.
int64_t ent_loop_many(int64_t site_number) {
  if (ent_mine.pieces) return 0;
  if (pthread_mutex_trylock(&ent_pool_lock) != 0) return 1;
  if (!ent_threads) ent_threads_started();
  int64_t now = ent_now();
  ent_before_noted(now);
  ent_site *site = ent_site_of((ent_micro)(uintptr_t)(2 * site_number + 1));
  int arm = ent_arm_of(site);
  // (ENT_THREADS_PLAIN=from,to: the loops of those numbers as plain
  // loops, the others on all threads; to find one that is not the same
  // both ways.)
  // (ENT_THREADS_FLIP=4,m,r: the loops whose number is r of m plain.)
  if (ent_flip == 4)
    arm = site_number % ent_flip_of == ent_flip_is ? 0 : ent_arm_count - 1;
  if (ent_plain_to > ent_plain_from)
    arm = site_number >= ent_plain_from && site_number < ent_plain_to
              ? 0
              : ent_arm_count - 1;
  int many = ent_arms[arm] > 1;
  if (site) {
    site->calls++;
    ent_before = site;
    ent_before_arm = arm;
    ent_before_began = now;
    ent_before_alone = 1;
  }
  ent_query_arm = many ? arm : -1;
  pthread_mutex_unlock(&ent_pool_lock);
  return many;
}
// The number of the loop this thread begins next (LowerToLoops says it
// before every loop for many threads): what is kept of the loop is kept
// by it, not by where its function is, which another build moves.
static _Thread_local int64_t ent_site_number = -1;
void ent_loop_site(int64_t number) { ent_site_number = number; }
// (The loops asked about are done: the loops after are their own.)
void ent_loop_done(void) { ent_query_arm = -1; }

void __kmpc_fork_call(void *where, int32_t count, void *body, ...) {
  (void)where;
  va_list rest;
  va_start(rest, body);
  void *given = count > 0 ? va_arg(rest, void *) : 0;
  va_end(rest);
  if (count > 1) {
    fprintf(stderr, "ent threads: a loop given %d things\n", count);
    abort();
  }
  ent_micro micro = (ent_micro)body;
  int32_t number = ent_mine.number, zero = 0;
  // (One of the loops ent_loop_many was asked about: on the threads it
  // said, timed there with the others of its query.)
  int asked_before = ent_query_arm;
  int64_t numbered = ent_site_number;
  ent_site_number = -1;
  ent_site *site = 0;
  int arm = asked_before;
  // In a loop already, or another thread of the program has the pool (a
  // partition's): here, on this thread.
  if (ent_mine.pieces || pthread_mutex_trylock(&ent_pool_lock) != 0) {
    ent_at before = ent_mine;
    ent_mine.piece = 0;
    ent_mine.pieces = 1;
    ent_mine.dealt = 0;
    micro(&number, &zero, given);
    ent_mine = before;
    return;
  }
  if (!ent_threads) ent_threads_started();
  int64_t began_all = ent_now();
  if (asked_before < 0) {
    ent_before_noted(began_all);
    site = ent_site_of(numbered >= 0 ? (ent_micro)(uintptr_t)(2 * numbered + 1)
                                     : micro);
    arm = ent_arm_of(site);
  }
  int asked = ent_arms[arm];
  int64_t work;
  if (asked == 1) {
    ent_mine.piece = 0;
    ent_mine.pieces = 1;
    ent_mine.dealt = 0;
    int64_t began = ent_now();
    micro(&number, &zero, given);
    work = ent_now() - began;
    ent_mine.pieces = 0;
  } else {
    ent_region *region = &ent_shared_region;
    region->body = micro;
    region->given = given;
    // (Finer where the loop took more than ENT_LONG.)
    const ent_site *known = site ? site : ent_before;
    int64_t took = known && known->tried[arm] ? known->took[arm] : 0;
    region->each = took * 1000 > ENT_LONG * ent_ticks_ms ? ENT_FINER : 1;
    if (asked * region->each > ENT_THREADS_MOST) region->each = 1;
    region->pieces = asked * region->each;
    atomic_store(&region->next, 0);
    atomic_store(&region->work, 0);
    for (int loop = 0; loop < ENT_LOOPS; loop++)
      atomic_store(&region->dealt[loop].made, 0);
    atomic_store(&region->asked, asked);
    uint64_t epoch = atomic_load(&region->epoch) + 1;
    atomic_store(&region->epoch, epoch);
    if (atomic_load(&ent_sleepers) > 0)
      for (int worker = 1; worker < asked; worker++) {
        ent_bed *bed = &ent_beds[worker];
        if (!atomic_load(&bed->asleep)) continue;
        pthread_mutex_lock(&bed->lock);
        pthread_cond_signal(&bed->woken);
        pthread_mutex_unlock(&bed->lock);
      }
    ent_pieces_taken(region, epoch);
    atomic_store(&region->epoch, epoch + 1);
    // (Asleep where the others take long yet: a core that only waits
    // takes power the others could use.)
    int64_t since = ent_now(), patience = ent_blocktime * ent_ticks_ms;
    if (patience < ent_ticks_ms / 20) patience = ent_ticks_ms / 20;
    for (int turns = 0; atomic_load(&region->inside) > 0;) {
      ENT_PAUSE();
      if (++turns < 64) continue;
      turns = 0;
      if (ent_now() - since < patience) continue;
      ent_bed *bed = &ent_beds[0];
      pthread_mutex_lock(&bed->lock);
      atomic_store(&bed->asleep, 1);
      while (atomic_load(&region->inside) > 0)
        pthread_cond_wait(&bed->woken, &bed->lock);
      atomic_store(&bed->asleep, 0);
      pthread_mutex_unlock(&bed->lock);
    }
    work = atomic_load(&region->work);
  }
  if (site) {
    site->calls++;
    site->work = site->calls == 1 ? work : (site->work * 7 + work) / 8;
    ent_before = site;
    ent_before_arm = arm;
    ent_before_began = began_all;
    ent_before_alone = 0;
  }
  pthread_mutex_unlock(&ent_pool_lock);
}

int32_t __kmpc_global_thread_num(void *where) {
  (void)where;
  return ent_mine.number;
}

// A piece's share of a loop's turns, `lower` to `upper` with both: the
// turns in as many equal stretches as pieces, the first ones a turn
// longer where they do not divide.
void __kmpc_for_static_init_8u(void *where, int32_t thread, int32_t schedule,
                               int32_t *last, uint64_t *lower, uint64_t *upper,
                               uint64_t *stride, int64_t step, int64_t chunk) {
  (void)where, (void)thread, (void)chunk;
  if (schedule != 34 || step != 1) {
    fprintf(stderr, "ent threads: a loop's schedule %d by %lld\n", schedule,
            (long long)step);
    abort();
  }
  uint64_t pieces = ent_mine.pieces ? ent_mine.pieces : 1, piece = ent_mine.piece;
  uint64_t turns = *upper - *lower + 1;
  uint64_t each = turns / pieces, more = turns % pieces;
  uint64_t from = *lower + piece * each + (piece < more ? piece : more);
  *lower = from;
  *upper = from + each - (piece < more ? 0 : 1);
  *stride = turns;
  if (last) *last = piece == (turns < pieces ? turns : pieces) - 1;
}

void __kmpc_for_static_fini(void *where, int32_t thread) {
  (void)where, (void)thread;
}

static _Thread_local uint64_t ent_alone_at[ENT_LOOPS], ent_alone_upper[ENT_LOOPS],
    ent_alone_chunk[ENT_LOOPS];

// A loop whose turns are dealt out as its pieces ask: `chunk` at a time
// from one count for all of them.
void __kmpc_dispatch_init_8u(void *where, int32_t thread, int32_t schedule,
                             uint64_t lower, uint64_t upper, int64_t step,
                             int64_t chunk) {
  (void)where, (void)thread, (void)schedule;
  if (step != 1 || ent_mine.dealt >= ENT_LOOPS) {
    fprintf(stderr, "ent threads: a dealt loop by %lld, the %d. of its region\n",
            (long long)step, ent_mine.dealt + 1);
    abort();
  }
  if (ent_mine.pieces <= 1) {
    // (One piece: a count of its own, since a loop begun in a loop comes
    // here while the shared one is another's.)
    ent_alone_at[ent_mine.dealt] = lower;
    ent_alone_upper[ent_mine.dealt] = upper;
    ent_alone_chunk[ent_mine.dealt] = chunk < 1 ? 1 : chunk;
    return;
  }
  __typeof__(&ent_shared_region.dealt[0]) loop =
      &ent_shared_region.dealt[ent_mine.dealt];
  int32_t none = 0;
  if (atomic_compare_exchange_strong(&loop->made, &none, 1)) {
    loop->upper = upper;
    loop->chunk = chunk < 1 ? 1 : chunk;
    atomic_store(&loop->at, lower);
    atomic_store(&loop->made, 2);
  } else {
    while (atomic_load(&loop->made) != 2) ENT_PAUSE();
  }
}

int32_t __kmpc_dispatch_next_8u(void *where, int32_t thread, int32_t *last,
                                uint64_t *lower, uint64_t *upper, uint64_t *stride) {
  (void)where, (void)thread;
  __typeof__(&ent_shared_region.dealt[0]) loop =
      &ent_shared_region.dealt[ent_mine.dealt];
  uint64_t from, most, chunk;
  if (ent_mine.pieces > 1) {
    chunk = loop->chunk;
    most = loop->upper;
    from = atomic_fetch_add(&loop->at, chunk);
  } else {
    chunk = ent_alone_chunk[ent_mine.dealt];
    most = ent_alone_upper[ent_mine.dealt];
    from = ent_alone_at[ent_mine.dealt];
    ent_alone_at[ent_mine.dealt] = from + chunk;
  }
  if (from > most || from + chunk < from) {
    ent_mine.dealt++;
    return 0;
  }
  *lower = from;
  *upper = from + chunk - 1 > most ? most : from + chunk - 1;
  if (stride) *stride = 1;
  if (last) *last = *upper == most;
  return 1;
}

void __kmpc_barrier(void *where, int32_t thread) { (void)where, (void)thread; }

// What the pieces reduce is put together one piece at a time.
int32_t __kmpc_reduce(void *where, int32_t thread, int32_t count, size_t size,
                      void *data, void *how, void *lock) {
  (void)where, (void)thread, (void)count, (void)size, (void)data, (void)how,
      (void)lock;
  // (One piece: nothing to wait for.)
  if (ent_mine.pieces <= 1) return 1;
  int free = 0;
  while (!atomic_compare_exchange_weak(&ent_reduce_lock, &free, 1)) {
    free = 0;
    ENT_PAUSE();
  }
  return 1;
}

void __kmpc_end_reduce(void *where, int32_t thread, void *lock) {
  (void)where, (void)thread, (void)lock;
  if (ent_mine.pieces <= 1) return;
  atomic_store(&ent_reduce_lock, 0);
}

int omp_in_parallel(void) { return ent_mine.pieces > 1; }
void omp_set_num_threads(int count) { ent_threads_set = count; }
int omp_get_max_threads(void) { return ent_threads ? ent_threads : 1; }
int omp_get_thread_num(void) { return ent_mine.number; }
