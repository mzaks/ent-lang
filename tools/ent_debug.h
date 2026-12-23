// Only included by debug test builds. Read the world in the paused test
// process, before the assertion unwinds or the next schedule runs.
#include <errno.h>
#include <stdbool.h>
#include <string.h>

enum debug_mode { DEBUG_WORLD, DEBUG_UNIQUES, DEBUG_LIST, DEBUG_ENTITY };
struct debug_query {
  enum debug_mode mode;
  char filter[256];
  uint64_t id, seen, skip, shown, count;
  int64_t row;
  int32_t archetype;
  bool more;
};

static bool debug_matches(struct debug_query *q, const char *component) {
  const char *dot = strrchr(component, '.');
  return !strcmp(q->filter, component) || (dot && !strcmp(q->filter, dot + 1));
}

static bool debug_begin(struct debug_query *q, uint64_t id) {
  if (q->shown == 20) {
    q->more = true;
    return false;
  }
  ++q->shown;
  fprintf(stderr, "#%" PRIu64, id);
  return true;
}

static void debug_count(struct debug_query *q, const char *components, int64_t n) {
  fprintf(stderr, "  [%" PRId64 "] %s\n", n, components);
  q->count += n;
}

static void debug_text(const char *bytes, size_t length, size_t capacity) {
  fputc('"', stderr);
  size_t end = capacity < 256 ? capacity : 256;
  for (size_t i = 0; i < length && i < end; i++) {
    unsigned char c = bytes[i];
    if (c == '"' || c == '\\')
      fputc('\\', stderr);
    if (c < 32 || c == 127)
      fprintf(stderr, "\\x%02x", c);
    else
      fputc(c, stderr);
  }
  fputs(length > end ? "...\"" : "\"", stderr);
}

#include "ent_world.h"
extern void *ent_test_world(void);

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

static bool debug_running;
static bool debug_into;
static void debug_stop(const char *file, int32_t line, int32_t column, const char *event) {
  bool failed = !event;
  if (!getenv("ENT_DEBUG_FILE") || getenv("ENT_TEST_CANDIDATE") ||
      (!failed && (debug_running || !getenv("ENT_DEBUG_STEP"))))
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
  fprintf(stderr, "\n%s  ", failed ? "Failed check" : event);
  debug_where(file, line, column);
  if (failed) {
    FILE *result = fopen(getenv("ENT_TEST_RESULT"), "r");
    if (result) {
      char text[512];
      if (fgets(text, sizeof(text), result))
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
      debug_running = true;
      return;
    }
    const char *space = " \t\r\n";
    char *command = strtok(input, space);
    if (!command)
      continue;
    char *arg = strtok(NULL, space);
    if (!strcmp(command, "quit") || !strcmp(command, "q")) {
      FILE *marker = quiet ? fopen(quiet, "w") : NULL;
      if (marker)
        fclose(marker);
      debug_running = true;
      return;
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
            "inputs                generated property values and bounds\n"
            "where                 show the current source location\n"
            "step (s)              enter systems and procedures in step mode\n"
            "next (n)              advance to the next test checkpoint\n"
            "continue (c)          resume this case until failure or completion\n"
            "quit (q)              finish this test file without more prompts\n", stderr);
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
  debug_stop(getenv("ENT_DEBUG_FILE"), line, column, event);
}

ENT_SAME_RESULT int32_t ent___test_statement(int32_t line, int32_t column, int32_t source) {
  if (!debug_into || debug_running || source < 1)
    return 0;
  const char *map = getenv("ENT_DEBUG_SOURCES");
  FILE *files = map ? fopen(map, "r") : NULL;
  if (!files)
    return 0;
  char file[4096];
  for (int32_t i = 0; i < source; ++i) {
    if (!fgets(file, sizeof(file), files)) {
      fclose(files);
      return 0;
    }
  }
  fclose(files);
  file[strcspn(file, "\n")] = 0;
  debug_stop(file, line, column, "Statement");
  return 0;
}

void ent___test_before_run(int32_t line, int32_t column) {
  debug_pause(line, column, "Before run");
}

void ent___test_after_run(int32_t line, int32_t column) {
  debug_pause(line, column, "After run");
}
