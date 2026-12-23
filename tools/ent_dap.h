// Private line protocol over two inherited pipes. Program output stays
// on stdout/stderr. Only compiler-assigned integers cross into the commands.
#include <poll.h>
#include <unistd.h>
#include "ent_frames.inc"

static FILE *dap_commands;
static int dap_depth, dap_limit = -1;
static const char *dap_reason;
static unsigned dap_ticks;

struct dap_frame {
  struct dap_frame *caller;
  const char *name, *file;
  int32_t line, column;
  struct debug_value *saved;
  size_t count;
  ent_entity current;
};
static struct dap_frame dap_root;
static struct dap_frame *dap_top = &dap_root;

ENT_SAME_RESULT int32_t ent___test_frame(int32_t id) {
  if (!debug_channel)
    return 0;
  if (id) {
    struct dap_frame *child = calloc(1, sizeof(*child));
    if (!child)
      exit(2);
    child->name = dap_names[id];
    child->caller = dap_top;
    dap_top->current = debug_current;
    dap_top->count = debug_count_values;
    if (debug_count_values) {
      size_t bytes = sizeof(*debug_values) * debug_count_values;
      dap_top->saved = malloc(bytes);
      if (!dap_top->saved)
        exit(2);
      memcpy(dap_top->saved, debug_values, bytes);
    }
    dap_top = child;
    ++dap_depth;
  } else {
    struct dap_frame *parent = dap_top->caller;
    if (!parent)
      exit(2);
    free(dap_top);
    dap_top = parent;
    --dap_depth;
    debug_current = parent->current;
    debug_count_values = parent->count;
    if (parent->saved) {
      memcpy(debug_values, parent->saved, sizeof(*debug_values) * parent->count);
      free(parent->saved);
      parent->saved = NULL;
    }
  }
  return 0;
}

static void dap_read(bool stopped) {
  for (;;) {
    if (!stopped) {
      struct pollfd fd = { .fd = fileno(dap_commands), .events = POLLIN };
      if (poll(&fd, 1, 0) <= 0)
        return;
    }
    char cmd[64];
    if (!fgets(cmd, sizeof(cmd), dap_commands))
      _exit(0);
    cmd[strcspn(cmd, "\n")] = 0;
    // Resolve only the requested page or entity while the world is paused.
    int32_t archetype;
    int64_t row;
    uint64_t id;
    if (stopped && sscanf(cmd, "rows %" SCNd32 " %" SCNd64, &archetype, &row) == 2 && row >= 0) {
      struct debug_query query = {.mode = DEBUG_ROWS, .archetype = archetype, .row = row};
      debug_visit(ent_test_world(), &query);
      fputs("rows-end\n", debug_channel);
      fflush(debug_channel);
    } else if (stopped && sscanf(cmd, "entity %" SCNu64, &id) == 1) {
      ent_world *world = ent_test_world();
      if (id < ENT_NO_ENTITY && ent_entity_alive(world, (ent_entity)id)) {
        struct debug_query query = {.mode = DEBUG_ENTITY, .id = id,
            .archetype = ent_entity_archetype(world, (ent_entity)id),
            .row = ent_entity_row(world, (ent_entity)id)};
        fputs("row\t", debug_channel);
        debug_visit(world, &query);
      }
      fputs("rows-end\n", debug_channel);
      fflush(debug_channel);
    } else if (!strcmp(cmd, "reset"))
      debug_clear();
    else if (!strncmp(cmd, "enable ", 7)) {
      unsigned index = debug_positive(cmd + 7);
      if (index && index < DEBUG_SITE_COUNT && !debug_sites[index].number) {
        debug_sites[index].number = index;
        ++debug_active;
      }
    } else if (!strcmp(cmd, "pause"))
      dap_reason = "pause";
    else if (stopped) {
      // A filtered breakpoint must preserve an in-progress step over/out.
      if (!strcmp(cmd, "skip"))
        return;
      dap_reason = !strcmp(cmd, "entry") ? "entry" : NULL;
      dap_limit = !strcmp(cmd, "stepIn") ? INT32_MAX :
                  !strcmp(cmd, "next") ? dap_depth :
                  !strcmp(cmd, "stepOut") ? dap_depth - 1 : -1;
      return;
    }
  }
}

__attribute__((constructor)) static void dap_connect(void) {
  const char *value = getenv("ENT_DAP_READ");
  if (!value || getenv("ENT_TEST_CANDIDATE"))
    return;
  int fd = debug_positive(value);
  dap_commands = fdopen(fd, "r");
  debug_channel = fdopen(debug_positive(getenv("ENT_DAP_WRITE")), "w");
  if (!dap_commands || !debug_channel)
    exit(2);
  setvbuf(dap_commands, NULL, _IONBF, 0);
#ifdef ENT_PROGRAM_DEBUG
  dap_root.name = "main";
#else
  dap_root.name = "test";
#endif
  for (size_t i = 1; i < DEBUG_SITE_COUNT; ++i)
    fprintf(debug_channel, "site\t%zu\t%d\t%s\n", i, debug_sites[i].line, debug_sites[i].file);
  fputs("ready\n", debug_channel);
  fflush(debug_channel);
  dap_read(true);
}

static void dap_checkpoint(const char *file, int32_t line, int32_t column,
                           const char *event, struct debug_site *site) {
  dap_top->file = file;
  dap_top->line = line;
  dap_top->column = column;
  if (!(++dap_ticks % 128))
    dap_read(false);
  unsigned index = site ? site->number : 0;
  const char *reason = !event ? "exception" : dap_reason;
  if (!reason && dap_depth <= dap_limit)
    reason = "step";
  if (!reason && !index)
    return;
  ent_world *world = ent_test_world();
  if (!world)
    return;
  fflush(stdout);
  fprintf(debug_channel, "stop\t%u\t%s\t%s\n", index, reason ? reason : "",
          event ? event : "Failed check");
  ent_entity current = debug_current;
  for (struct dap_frame *f = dap_top; f; f = f->caller) {
    if (!f->file)
      continue;
    fprintf(debug_channel, "frame\t%d\t%d\t%s\t%s\n", f->line, f->column, f->name, f->file);
    if (f != dap_top)
      debug_current = f->current;
    debug_bindings(world, NULL, f == dap_top ? debug_values : f->saved,
                   f == dap_top ? debug_count_values : f->count);
    if (debug_current != ENT_NO_ENTITY) {
      fputs("local\tcurrent\tentity\t", debug_channel);
      debug_show_current(world, NULL);
    }
  }
  debug_current = current;
  fputs("world\n", debug_channel);
  struct debug_query query = {.mode = DEBUG_WORLD};
  debug_visit(world, &query);
  fprintf(debug_channel, "Live entities = %" PRIu64 "\nend\n", query.count);
  fflush(debug_channel);
  dap_read(true);
}
