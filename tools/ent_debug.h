// Read live world state in a paused native test or program.
#include <errno.h>
#include <stdbool.h>
#include <string.h>

enum debug_mode { DEBUG_WORLD, DEBUG_UNIQUES, DEBUG_LIST, DEBUG_ENTITY, DEBUG_ROWS };
struct debug_query {
  enum debug_mode mode;
  char filter[256];
  const char *only;
  uint64_t id, seen, skip, shown, count;
  int64_t row;
  int32_t archetype;
  bool more;
};

static bool debug_matches(struct debug_query *q, const char *component) {
  const char *dot = strrchr(component, '.');
  return !strcmp(q->filter, component) || (dot && !strcmp(q->filter, dot + 1));
}

static FILE *debug_channel;
static FILE *debug_output(void) { return debug_channel ? debug_channel : stderr; }

static bool debug_begin(struct debug_query *q, uint64_t id) {
  if (q->shown == 20) {
    q->more = true;
    return false;
  }
  ++q->shown;
  if (q->mode == DEBUG_ROWS)
    fputs("row\t", debug_channel);
  fprintf(debug_output(), "#%" PRIu64, id);
  return true;
}

static void debug_count(struct debug_query *q, int32_t index,
                        const char *components, int64_t n) {
  if (debug_channel)
    fprintf(debug_channel, "archetype\t%d\t%" PRId64 "\t%s\n", index, n, components);
  else
    fprintf(stderr, "  [%" PRId64 "] %s\n", n, components);
  q->count += n;
}

// Names are identifiers and debug_text escapes control characters. Keep
// field boundaries independent of the human-readable terminal syntax.
static void debug_component(const char *name) {
  if (debug_channel)
    fprintf(debug_channel, "\tcomponent\t%s", name);
  else
    fprintf(stderr, "  %s", name);
}

static void debug_field(const char *name, const char *type) {
  if (debug_channel)
    fprintf(debug_channel, "\tfield\t%s\t%s\t", name, type);
  else
    fprintf(stderr, " %s=", name);
}

static void debug_text(const char *bytes, size_t length, size_t capacity) {
  fputc('"', debug_output());
  size_t end = capacity < 256 ? capacity : 256;
  for (size_t i = 0; i < length && i < end; i++) {
    unsigned char c = bytes[i];
    if (c == '"' || c == '\\')
      fputc('\\', debug_output());
    if (c < 32 || c == 127)
      fprintf(debug_output(), "\\x%02x", c);
    else
      fputc(c, debug_output());
  }
  fputs(length > end ? "...\"" : "\"", debug_output());
}

static int32_t debug_save_text(int32_t id, const char *bytes, uint32_t length);
#include "ent_world.h"
extern void *ent_test_world(void);

// The compiler emits one reset followed by the visible bindings at each stop.
static const struct debug_description {
  const char *name, *type, *kind;
} debug_descriptions[] = {
  {0}, {0}, // reset and current entity
#include "ent_bindings.inc"
};

struct debug_value {
  int32_t id;
  union {
    int64_t number;
    double real;
    ent_entity entity;
    struct { uint32_t length; char bytes[256]; } text;
  };
};
static struct debug_value debug_values[sizeof(debug_descriptions) / sizeof(*debug_descriptions)];
static size_t debug_count_values;
static ent_entity debug_current = ENT_NO_ENTITY;

static struct debug_value *debug_slot(int32_t id) {
  size_t capacity = sizeof(debug_values) / sizeof(*debug_values);
  if (id < 2 || (size_t)id >= capacity || debug_count_values >= capacity) {
    fputs("Invalid debugger binding map.\n", debug_output());
    exit(2);
  }
  struct debug_value *v = &debug_values[debug_count_values++];
  v->id = id;
  return v;
}

static int32_t debug_save_text(int32_t id, const char *bytes, uint32_t length) {
  struct debug_value *v = debug_slot(id);
  v->text.length = length;
  memcpy(v->text.bytes, bytes, length < sizeof(v->text.bytes) ? length : sizeof(v->text.bytes));
  return 0;
}

ENT_SAME_RESULT int32_t ent___test_text_dynamic(int32_t id, const ent_text *v) {
  return debug_save_text(id, v ? v->bytes : "", v ? v->length : 0);
}

ENT_SAME_RESULT int32_t ent___test_local(int32_t id, int64_t number) {
  if (!id) {
    debug_count_values = 0;
    debug_current = ENT_NO_ENTITY;
  } else {
    debug_slot(id)->number = number;
  }
  return 0;
}

ENT_SAME_RESULT int32_t ent___test_real(int32_t id, double real) {
  debug_slot(id)->real = real;
  return 0;
}

ENT_SAME_RESULT int32_t ent___test_entity(int32_t id, int64_t bits) {
  ent_entity entity = (ent_entity)bits;
  if (id == 1)
    debug_current = entity;
  else
    debug_slot(id)->entity = entity;
  return 0;
}

static void debug_show_current(ent_world *world, const char *component) {
  if (debug_current == ENT_NO_ENTITY || !ent_entity_alive(world, debug_current)) {
    fputs("No current entity.\n", debug_output());
    return;
  }
  struct debug_query query = {.mode = DEBUG_ENTITY, .id = debug_current,
      .archetype = ent_entity_archetype(world, debug_current),
      .row = ent_entity_row(world, debug_current), .only = component};
  if (component)
    snprintf(query.filter, sizeof(query.filter), "%s", component);
  debug_visit(world, &query);
  if (!query.shown)
    fputs("<absent>\n", debug_output());
}

static void debug_bindings(ent_world *world, const char *name,
                           const struct debug_value *values, size_t count) {
  bool found = false;
  for (size_t i = 0; i < count; ++i) {
    struct debug_value v = values[i];
    const struct debug_description *d = &debug_descriptions[v.id];
    if (name && strcmp(name, d->name))
      continue;
    found = true;
    if (debug_channel)
      fprintf(debug_channel, "local\t%s\t%s\t", d->name, d->type);
    else
      fprintf(stderr, "%s  ", d->name);
    if (!strcmp(d->kind, "component")) {
      debug_show_current(world, d->type);
      continue;
    }
    if (!debug_channel)
      fprintf(stderr, "%s  ", d->type);
    if (!strcmp(d->kind, "entity")) {
      if (v.entity == ENT_NO_ENTITY)
        fputs("none", debug_output());
      else
        fprintf(debug_output(), "#%" PRIu64, (uint64_t)v.entity);
    } else if (!strcmp(d->kind, "text"))
      debug_text(v.text.bytes, v.text.length, sizeof(v.text.bytes));
    else if (!strcmp(d->kind, "float"))
      fprintf(debug_output(), "%.17g", v.real);
    else if (!strcmp(d->type, "bool"))
      fputs(v.number ? "true" : "false", debug_output());
    else if (!strcmp(d->kind, "unsigned"))
      fprintf(debug_output(), "%" PRIu64, (uint64_t)v.number);
    else if (!strcmp(d->kind, "signed"))
      fprintf(debug_output(), "%" PRId64, v.number);
    else
      fputs("<unavailable>", debug_output());
    fputc('\n', debug_output());
  }
  if (!found && !debug_channel)
    fputs(name ? "No such local binding.\n" : "No visible locals.\n", debug_output());
}

static void debug_where(const char *file, int32_t line, int32_t column) {
  fprintf(stderr, "%s:%d:%d  %s\n", file, line, column, getenv("ENT_DEBUG_NAME"));
  if (getenv("ENT_TEST_TRIAL"))
    fprintf(stderr, "  seed %s, case %s\n", getenv("ENT_TEST_SEED"), getenv("ENT_TEST_TRIAL"));
  FILE *source = fopen(file, "r");
  if (!source)
    return;
  int c;
  while (line > 1 && (c = getc(source)) != EOF)
    if (c == '\n')
      --line;
  while ((c = getc(source)) != EOF && c != '\n')
    fputc(c, stderr);
  fputc('\n', stderr);
  fclose(source);
}

struct debug_site {
  int32_t source, line;
  const char *file;
  unsigned number;
};
#include "ent_sites.inc"

#define DEBUG_SITE_COUNT (sizeof(debug_sites) / sizeof(*debug_sites))
static unsigned debug_next_number = 1;
static size_t debug_active;

// The compiler sorts by buffer ID then line. Index zero is a sentinel.
static struct debug_site *debug_find(int32_t source, int32_t line) {
  size_t lo = 1, hi = DEBUG_SITE_COUNT;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    struct debug_site *site = &debug_sites[mid];
    if (site->source == source && site->line == line)
      return site;
    if (site->source < source || (site->source == source && site->line < line))
      lo = mid + 1;
    else
      hi = mid;
  }
  return NULL;
}

static int32_t debug_positive(const char *text) {
  if (!text || *text < '0' || *text > '9')
    return 0;
  char *end;
  errno = 0;
  long n = strtol(text, &end, 10);
  return errno || *end || n < 1 || n > INT32_MAX ? 0 : (int32_t)n;
}

static void debug_list_site(const struct debug_site *site) {
  fprintf(stderr, "Breakpoint %u at %s:%d\n", site->number, site->file, site->line);
}

// Match complete path components, rejecting ambiguous module basenames.
static bool debug_break(const char *spec, const char *current, bool announce) {
  const char *colon = spec ? strrchr(spec, ':') : NULL;
  int32_t line = debug_positive(colon ? colon + 1 : spec);
  if (!line || colon == spec) {
    fputs("Usage: break [FILE:]LINE\n", stderr);
    return false;
  }
  const char *file = current;
  if (colon) {
    file = NULL;
    if (!strncmp(spec, "./", 2))
      spec += 2;
    size_t length = colon - spec;
    for (size_t i = 1; i < DEBUG_SITE_COUNT; ++i) {
      const char *path = debug_sites[i].file;
      size_t size = strlen(path);
      if (size < length || (size > length && (spec[0] == '/' || path[size-length-1] != '/')) ||
          strncmp(path + size - length, spec, length))
        continue;
      if (file && strcmp(file, path)) {
        fputs("Ambiguous source file. Use a longer path.\n", stderr);
        return false;
      }
      file = path;
    }
  }
  for (size_t i = 1; file && i < DEBUG_SITE_COUNT; ++i) {
    struct debug_site *site = &debug_sites[i];
    if (site->line != line || strcmp(site->file, file))
      continue;
    if (!site->number) {
      site->number = debug_next_number++;
      ++debug_active;
    }
    if (announce)
      debug_list_site(site);
    return true;
  }
  fprintf(stderr, "No executable location for %s.\n", spec);
  return false;
}

static void debug_clear(void) {
  for (size_t i = 1; i < DEBUG_SITE_COUNT; ++i)
    debug_sites[i].number = 0;
  debug_active = 0;
}

static void debug_delete(const char *arg) {
  unsigned n = debug_positive(arg);
  for (size_t i = 1; n && i < DEBUG_SITE_COUNT; ++i) {
    if (debug_sites[i].number == n) {
      debug_sites[i].number = 0;
      --debug_active;
      fprintf(stderr, "Deleted breakpoint %u.\n", n);
      return;
    }
  }
  fputs("No such breakpoint.\n", stderr);
}

#ifdef ENT_DAP
#include "ent_dap.h"
#endif

static bool debug_running;
static bool debug_into;
// Where the program was last, for a stop of its own (debug_broken).
static int32_t debug_last_source, debug_last_line, debug_last_column;
__attribute__((constructor)) static void debug_start(void) {
  for (size_t i = 0; debug_initial[i]; ++i) {
    if (!debug_break(debug_initial[i], getenv("ENT_DEBUG_FILE"), false))
      exit(2);
    debug_running = true;
  }
}

static void debug_stop(const char *file, int32_t line, int32_t column,
                       const char *event, struct debug_site *site) {
  unsigned breakpoint = site ? site->number : 0;
#ifdef ENT_DAP
  if (debug_channel) {
    dap_checkpoint(file, line, column, event, site);
    return;
  }
#endif
  bool failed = !event;
  if (!getenv("ENT_DEBUG_FILE") || getenv("ENT_TEST_CANDIDATE") ||
      (!failed && !breakpoint && (debug_running || !getenv("ENT_DEBUG_STEP"))))
    return;
  const char *quiet = getenv("ENT_DEBUG_QUIET");
  FILE *disabled = quiet ? fopen(quiet, "r") : NULL;
  if (disabled) {
    fclose(disabled);
    return;
  }
  ent_world *world = ent_test_world();
  if (!world)
    return;
  fflush(stdout);
  debug_running = false;
  if (breakpoint)
    fprintf(stderr, "\nHit breakpoint %u  ", breakpoint);
  else
    fprintf(stderr, "\n%s  ", failed ? "Failed check" : event);
  debug_where(file, line, column);
  if (failed) {
    const char *path = getenv("ENT_TEST_RESULT");
    FILE *result = path ? fopen(path, "r") : NULL;
    if (result) {
      char text[512];
      // (Why the program stopped itself was said already, see ent_stop.)
      if (fgets(text, sizeof(text), result) && strcmp(text, "stop\n"))
        while (fgets(text, sizeof(text), result))
          fputs(text, stderr);
      fputc('\n', stderr);
      fclose(result);
    }
  }
  fputs("Type help for commands.\n", stderr);
  struct debug_query query = {0};
  char input[512];
  for (;;) {
    fputs("ent> ", stderr);
    fflush(stderr);
    if (!fgets(input, sizeof(input), stdin)) {
      debug_clear();
      debug_running = true;
      return;
    }
    const char *space = " \t\r\n";
    char *command = strtok(input, space);
    if (!command)
      continue;
    if (!strcmp(command, "break") || !strcmp(command, "b")) {
      char *spec = strtok(NULL, "\r\n");
      if (spec) {
        spec += strspn(spec, space);
        size_t length = strlen(spec);
        while (length && strchr(space, spec[length - 1]))
          spec[--length] = 0;
      }
      if (!getenv("ENT_DEBUG_STEP"))
        fputs("Use ent test --step to set breakpoints.\n", stderr);
      else
        debug_break(spec, file, true);
      continue;
    }
    char *arg = strtok(NULL, space);
    if (!strcmp(command, "breakpoints")) {
      if (!debug_active)
        fputs("No breakpoints.\n", stderr);
      for (size_t i = 1; i < DEBUG_SITE_COUNT; ++i)
        if (debug_sites[i].number)
          debug_list_site(&debug_sites[i]);
      continue;
    }
    if (!strcmp(command, "delete")) {
      debug_delete(arg);
      continue;
    }
    if (!strcmp(command, "clear")) {
      debug_clear();
      fputs("Cleared all breakpoints.\n", stderr);
      continue;
    }
    if (!strcmp(command, "quit") || !strcmp(command, "q")) {
#ifdef ENT_PROGRAM_DEBUG
      exit(failed ? 3 : 0); // (as it would have ended: ent_stop)
#else
      debug_clear();
      FILE *marker = quiet ? fopen(quiet, "w") : NULL;
      if (marker)
        fclose(marker);
      debug_running = true;
      return;
#endif
    }
    if (!strcmp(command, "continue") || !strcmp(command, "c")) {
      debug_running = true;
      return;
    }
    if (!strcmp(command, "step") || !strcmp(command, "s")) {
      debug_into = true;
      return;
    }
    if (!strcmp(command, "next") || !strcmp(command, "n")) {
      debug_into = false;
      return;
    }
    if (!strcmp(command, "current")) {
      debug_show_current(world, NULL);
      continue;
    }
    if (!strcmp(command, "locals") || !strcmp(command, "print")) {
      if (*command == 'p' && !arg)
        fputs("Usage: print NAME\n", stderr);
      else
        debug_bindings(world, *command == 'p' ? arg : NULL, debug_values, debug_count_values);
      continue;
    }
    if (!strcmp(command, "where")) {
      debug_where(file, line, column);
      continue;
    }
    if (!strcmp(command, "inputs")) {
      const char *path = getenv("ENT_TEST_INPUTS");
      FILE *in = path ? fopen(path, "r") : NULL;
      if (in) {
        char draw[512];
        fputs("type value min max line:column\n", stderr);
        while (fgets(draw, sizeof(draw), in))
          fputs(draw, stderr);
        fclose(in);
      } else {
        fputs("No generated inputs.\n", stderr);
      }
      continue;
    }
    if (!strcmp(command, "more")) {
      if (!query.more) {
        fputs("No more entities.\n", stderr);
        continue;
      }
      query.skip += query.shown;
      query.seen = query.shown = 0;
      query.more = false;
    } else if (!strcmp(command, "world") || !strcmp(command, "uniques")) {
      query = (struct debug_query){.mode = *command == 'w' ? DEBUG_WORLD : DEBUG_UNIQUES};
    } else if (!strcmp(command, "entities")) {
      query = (struct debug_query){.mode = DEBUG_LIST};
      if (arg)
        snprintf(query.filter, sizeof(query.filter), "%s", arg);
    } else if (!strcmp(command, "entity")) {
      if (arg && *arg == '#')
        ++arg;
      char *end;
      errno = 0;
      uint64_t id = arg ? strtoull(arg, &end, 10) : 0;
      if (!arg || !*arg || *arg == '-' || *end || errno) {
        fputs("Usage: entity ID\n", stderr);
        continue;
      }
      if (id >= ENT_NO_ENTITY || !ent_entity_alive(world, (ent_entity)id)) {
        fputs("No matching live entity.\n", stderr);
        continue;
      }
      query = (struct debug_query){.mode = DEBUG_ENTITY, .id = id,
          .archetype = ent_entity_archetype(world, (ent_entity)id),
          .row = ent_entity_row(world, (ent_entity)id)};
    } else {
      fputs("world                 counts by archetype and unique values\n"
            "uniques               unique values\n"
            "entities [Component]  list up to 20 matching entities\n"
            "more                  next page\n"
            "entity ID             inspect one live entity\n"
            "locals                visible bindings and their values\n"
            "print NAME            inspect a local binding\n"
            "current               inspect the current query entity\n"
#ifndef ENT_PROGRAM_DEBUG
            "inputs                generated property values and bounds\n"
#endif
            "break (b) [FILE:]LINE set a source breakpoint\n"
            "breakpoints           list breakpoints\n"
            "delete NUMBER         remove one breakpoint\n"
            "clear                 remove all breakpoints\n"
            "where                 show the current source location\n"
            "step (s)              enter systems and procedures in step mode\n"
#ifdef ENT_PROGRAM_DEBUG
            "next (n)              advance to the next schedule checkpoint\n"
            "continue (c)          resume until a breakpoint or exit\n"
            "quit (q)              stop the program now\n", stderr);
#else
            "next (n)              advance to the next test checkpoint\n"
            "continue (c)          resume until breakpoint, failure or completion\n"
            "quit (q)              finish this test file without more prompts\n", stderr);
#endif
      continue;
    }
    debug_visit(world, &query);
    if (query.mode == DEBUG_WORLD)
      fprintf(stderr, "Live entities: %" PRIu64 "\n", query.count);
    else if (query.mode != DEBUG_UNIQUES && !query.shown)
      fputs("No matching live entity.\n", stderr);
    if (query.more)
      fputs("Type more for the next page.\n", stderr);
  }
}

static void debug_pause(int32_t line, int32_t column, const char *event) {
  // Schedule and test checkpoints belong to the main input buffer.
  // Stop on entry only, even when both boundaries have the same location.
  struct debug_site *site = debug_active && event && strncmp(event, "After ", 6)
      ? debug_find(1, line) : NULL;
  debug_last_source = 0;
  debug_last_line = line;
  debug_last_column = column;
  debug_stop(getenv("ENT_DEBUG_FILE"), line, column, event, site);
}

// The program is about to stop itself (ent_on_stop): a last look at the world
// as it is, at the statement that was running.
static void debug_broken(void) {
  struct debug_site *site = debug_last_source
      ? debug_find(debug_last_source, debug_last_line) : NULL;
  debug_stop(site ? site->file : getenv("ENT_DEBUG_FILE"), debug_last_line,
             debug_last_column, NULL, NULL);
}

ENT_SAME_RESULT int32_t ent___test_statement(int32_t line, int32_t column, int32_t source) {
  debug_last_source = source;
  debug_last_line = line;
  debug_last_column = column;
  bool stepping = debug_channel || (debug_into && !debug_running);
  if (!stepping && !debug_active)
    return 0;
  struct debug_site *site = debug_find(source, line);
  if (site && (stepping || site->number))
    debug_stop(site->file, line, column, "Statement", site);
  return 0;
}

void ent___test_before_run(int32_t line, int32_t column) {
#ifdef ENT_PROGRAM_DEBUG
  ent___test_local(0, 0);
  debug_pause(line, column, "Before schedule");
#else
  debug_pause(line, column, "Before run");
#endif
}

void ent___test_after_run(int32_t line, int32_t column) {
#ifdef ENT_PROGRAM_DEBUG
  ent___test_local(0, 0);
  debug_pause(line, column, "After schedule");
#else
  debug_pause(line, column, "After run");
#endif
}
