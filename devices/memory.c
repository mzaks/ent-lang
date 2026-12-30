// Where a program's world lives: what the compiler calls for the memory of
// the world when `main` starts (devices/memory.c is linked into every
// program, as devices/sends.c is).
//
// The world is as large as its capacities say; the rows it never uses cost
// address space, not memory. It is mapped (`mmap`) without the system
// promising the memory up front, and its first pages, which the program
// sets, are the only ones used at first. The first 4 MB of each of its
// arrays are kept in small pages, the rest left to the system's huge
// pages (ent_world_pages, below).
//
// With ENT_WORLD_DIR set where the program runs, the world is a file in
// that directory (made sparse, and gone when the program ends), mapped
// shared: the system keeps in memory the pages the program goes to now and
// writes the others to the file, so a world larger than the machine's
// memory runs, slowly where it goes to much of it at once. On many ranks
// each rank's world is a file of its own.
//
// In a web page (Emscripten) the world is memory the WebAssembly memory
// grows by (sbrk), which comes as noughts and costs the browser the pages
// the program goes to: Emscripten's own mmap would write noughts over all
// of it. It is never given back (the page goes, with all its memory), and
// the whole world counts against the 4 GB WebAssembly's memory may be: a
// world made for the machine may need smaller capacities (ent build
// --capacity).
//
// On Windows the world is memory the system commits at once (VirtualAlloc):
// committed pages count against the memory and paging file together, but
// only those the program goes to take memory. ENT_WORLD_DIR is not read
// there.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/stat.h>
#include <sys/syscall.h>
#endif
#include "world_file.h"
#endif

// (The world's alignment: WorldLayout::kArenaAlignment.)
#define ENT_WORLD_ALIGNMENT 16384

// (Each partition's own, where a process runs several: devices/ranks.c.)
static _Thread_local void *ent_world_base = 0;
static _Thread_local size_t ent_world_length = 0;

#ifdef ENT_TEST_DEBUG
static _Thread_local void *test_world;
void *ent_test_world(void) { return test_world; }
#endif

#ifndef _WIN32
static void ent_world_fails(const char *what) {
  fprintf(stderr, "ent: no memory for the world (%s): %s\n", what,
          strerror(errno));
  exit(1);
}
#endif

// The memory of a world of `bytes`, aligned as the world wants it.
void *ent_world_memory(int64_t bytes) {
  // (A machine of 32-bit addresses, WebAssembly's, has at most 4 GB.)
  if ((uint64_t)bytes > (uint64_t)(SIZE_MAX - ENT_WORLD_ALIGNMENT)) {
    fprintf(stderr, "ent: no memory for the world (%lld bytes): more than "
            "this machine's addresses reach; smaller capacities would do "
            "(ent build --capacity)\n", (long long)bytes);
    exit(1);
  }
  size_t length = (size_t)bytes + ENT_WORLD_ALIGNMENT;
#ifdef _WIN32
  void *base = VirtualAlloc(0, length, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!base) {
    fprintf(stderr, "ent: no memory for the world (%lld bytes): error %lu\n",
            (long long)length, (unsigned long)GetLastError());
    exit(1);
  }
#elif defined(__EMSCRIPTEN__)
  void *base = sbrk((intptr_t)length);
  if (base == (void *)-1) {
    fprintf(stderr, "ent: no memory for the world (%lld bytes; a web page's "
            "is at most 4 GB)\n", (long long)length);
    exit(1);
  }
#else
  const char *directory = getenv("ENT_WORLD_DIR");
  void *base;
  if (directory && *directory) {
    char path[4096];
    snprintf(path, sizeof path, "%s/ent-world.%ld.XXXXXX", directory,
             (long)getpid());
    int file = ent_world_file(path);
    if (file < 0)
      ent_world_fails(path);
    if (ftruncate(file, (off_t)length) != 0)
      ent_world_fails(path);
    base = mmap(0, length, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE,
                file, 0);
    close(file);
  } else {
    base = mmap(0, length, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  }
  if (base == MAP_FAILED)
    ent_world_fails(directory && *directory ? directory : "mmap");
#endif
  ent_world_base = base;
  ent_world_length = length;
  uintptr_t at = ((uintptr_t)base + ENT_WORLD_ALIGNMENT - 1) &
                 ~(uintptr_t)(ENT_WORLD_ALIGNMENT - 1);
#ifdef ENT_TEST_DEBUG
  test_world = (void *)at;
#endif
  return (void *)at;
}

// Which pages of the world are huge (2 MB, where the system makes them
// so: transparent huge pages): the world is told where each of its arrays
// starts (`starts`, offsets from `world`, the world's length last), and
// keeps the first ENT_SMALL_PAGES bytes of each in small pages (4 KB).
// An array the program hardly uses (an archetype of a few entities, a
// buffer of a few rows, in a world made for millions) then costs the
// pages it writes, not 2 MB each; one it goes over much has huge pages
// from there on, which a random read of it finds in fewer steps (a hash
// index's slots at 4 million keys: 9% faster than in small pages).
// ENT_HUGE_PAGES=all leaves every page to the system, =none keeps every
// page small.
#define ENT_SMALL_PAGES (4 << 20)

void ent_world_pages(void *world, const int64_t *starts, int64_t count) {
#if defined(_WIN32) || defined(__EMSCRIPTEN__) || !defined(MADV_NOHUGEPAGE)
  (void)world, (void)starts, (void)count;
#else
  const char *how = getenv("ENT_HUGE_PAGES");
  const char *directory = getenv("ENT_WORLD_DIR");
  if ((how && strcmp(how, "all") == 0) || (directory && *directory) ||
      count < 1)
    return;
  uintptr_t base = (uintptr_t)world, page = 4096;
  int64_t end = starts[count - 1];
  if (how && strcmp(how, "none") == 0) {
    madvise((void *)base, (size_t)end, MADV_NOHUGEPAGE);
    return;
  }
  // (From the page an array starts in to the page its first
  // ENT_SMALL_PAGES end in, or where the next starts; arrays next to
  // each other in one call.)
  uintptr_t from = 0, to = 0;
  for (int64_t i = 0; i + 1 < count; ++i) {
    int64_t small = starts[i] + ENT_SMALL_PAGES;
    if (small > starts[i + 1])
      small = starts[i + 1];
    uintptr_t first = (base + (uintptr_t)starts[i]) & ~(page - 1);
    uintptr_t last = (base + (uintptr_t)small + page - 1) & ~(page - 1);
    if (first <= to) {
      if (last > to)
        to = last;
      continue;
    }
    if (to > from)
      madvise((void *)from, to - from, MADV_NOHUGEPAGE);
    from = first;
    to = last;
  }
  if (to > from)
    madvise((void *)from, to - from, MADV_NOHUGEPAGE);
#endif
}

#ifdef _WIN32
// (The compiler's `main` names aligned_alloc for a world without
// ent_world_memory, which never is where this file is linked; Windows's C
// library has none to name.)
void *aligned_alloc(size_t alignment, size_t size) {
  return _aligned_malloc(size, alignment);
}
#endif

// What looks at the world where the program stops, before it ends: a test's
// record of why (tools/ent_test.c), the debugger (tools/ent_debug.h). None
// in any other program.
void (*ent_on_stop)(const char *message);

// Where a check the compiler made fails (no room for another row, ...;
// see --ent-stops): what the program wrote before, then why, and the
// program stops.
// (On many threads several may fail at once: the first says so and stops
// the program, the others wait for that.)
void ent_stop(const char *message) {
  static char stopping;
  if (__atomic_test_and_set(&stopping, __ATOMIC_ACQ_REL))
    for (;;)
#ifdef _WIN32
      Sleep(1000);
#else
      sleep(1);
#endif
  fflush(stdout);
  fprintf(stderr, "%s\n", message);
  if (ent_on_stop)
    ent_on_stop(message);
  exit(3);
}

// Where a unique index finds a second entity of a key (ent.index.duplicate,
// see docs/indexes.md): the entities, and the key where it is a whole
// number; and the program stops.
void ent_index_duplicate(int64_t key, int64_t has_key, int64_t a, int64_t b) {
  char message[160];
  int said = snprintf(message, sizeof message,
                      "ent: a unique index has two entities of one key: %lld "
                      "and %lld",
                      (long long)a, (long long)b);
  if (has_key)
    snprintf(message + said, sizeof message - (size_t)said, " have %lld",
             (long long)key);
  ent_stop(message);
}

#ifndef _WIN32
// What kind of file `path` is and who may read it (st_mode), 0 where there
// is none. (On Linux by the kernel's own call: this file is in every
// program, and glibc's `stat` would ask for glibc 2.33 where it runs.)
static mode_t ent_file_mode(const char *path) {
#if defined(__linux__) && defined(SYS_statx)
  struct statx old;
  if (syscall(SYS_statx, AT_FDCWD, path, 0, STATX_TYPE | STATX_MODE, &old))
    return 0;
  return old.stx_mode;
#else
  struct stat old;
  return stat(path, &old) ? 0 : old.st_mode;
#endif
}
#endif

// The file a world is saved to (ent_world_save, in the header made for the
// program). What was saved before under this name must not be lost where
// saving fails: the disk is full, the program is killed, the power goes. So
// the world is written to a second file next to it, `path`.new, and that
// takes the name only when it is whole and on the disk (fsync): there is
// always the old world or the new one. A `path`.new a dead program left is
// written over by the next.
//
// `*fresh` is the second file's name, to be handed to ent_world_file_done.
// It is NULL where `path` is there and no plain file (/dev/stdout, a pipe):
// that is written to as it is. A link stays one: what it points to is
// replaced.
FILE *ent_world_file_new(const char *path, char **fresh) {
  *fresh = NULL;
  char *real = NULL;
#ifndef _WIN32
  mode_t old = ent_file_mode(path);
  if (old && !S_ISREG(old))
    return fopen(path, "wb");
  if (old && (real = realpath(path, NULL)))
    path = real;
#endif
  size_t length = strlen(path);
  FILE *file = NULL;
  if ((*fresh = (char *)malloc(length + 5))) {
    memcpy(*fresh, path, length);
    memcpy(*fresh + length, ".new", 5);
    file = fopen(*fresh, "wb");
  }
#ifndef _WIN32
  // (Who may read the old one may read the new one.)
  if (file && old)
    (void)!fchmod(fileno(file), old & 07777);
#endif
  if (!file) {
    free(*fresh);
    *fresh = NULL;
  }
  free(real);
  return file;
}

// The file is written, or not (`written`): whether it now has the name.
bool ent_world_file_done(FILE *file, char *fresh, bool written) {
  written = fflush(file) == 0 && written;
  if (!fresh)
    return fclose(file) == 0 && written;
#ifdef _WIN32
  written = written && _commit(_fileno(file)) == 0;
#else
  written = written && fsync(fileno(file)) == 0;
#endif
  written = fclose(file) == 0 && written;
  // (The name without .new.)
  size_t length = strlen(fresh) - 4;
  char *path = (char *)malloc(length + 1);
  if (path) {
    memcpy(path, fresh, length);
    path[length] = 0;
  }
#ifdef _WIN32
  // (rename does not replace a file there.)
  written = written && path &&
            MoveFileExA(fresh, path,
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
#else
  written = written && path && rename(fresh, path) == 0;
#endif
  if (!written)
    remove(fresh);
  free(path);
  free(fresh);
  return written;
}

// The world's memory given back when `main` ends.
void ent_world_free(void *world) {
  (void)world;
  if (ent_world_base)
#ifdef _WIN32
    VirtualFree(ent_world_base, 0, MEM_RELEASE);
#elif defined(__EMSCRIPTEN__)
    ;
#else
    munmap(ent_world_base, ent_world_length);
#endif
#ifdef ENT_TEST_DEBUG
  test_world = NULL;
#endif
  ent_world_base = 0;
  ent_world_length = 0;
}
