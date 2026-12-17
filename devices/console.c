// The console device (devices/console.ent): what it does to standard
// output. Compiled with the program, against the declarations generated
// for it (ent_extern.h); it never sees the world.

#include "ent_extern.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Where it writes: standard output, or where devices/ranks.c says a
// partition's lines are kept (what a `for` over distributed entities
// writes, on many ranks).
__attribute__((weak)) FILE *ent_stdout(void) { return stdout; }

void ent_console_put(const ent_text *line) {
  FILE *out = ent_stdout();
  fwrite(line->bytes, 1, line->length, out);
  fputc('\n', out);
}

void ent_console_flush(void) { fflush(ent_stdout()); }

static int ent_console_over = 0;

const ent_text *ent_console_input_line(void) {
  fflush(ent_stdout());
#if defined(__EMSCRIPTEN__)
  ent_console_over = 1;
  return 0;
#else
  // (As long as it is: read in parts until its end is there.)
  size_t room = 256, length = 0;
  char *line = malloc(room);
  int ended = 0;
  while (line && !ended && fgets(line + length, (int)(room - length), stdin)) {
    length += strlen(line + length);
    ended = length > 0 && line[length - 1] == '\n';
    if (!ended && length + 1 >= room) {
      char *more = realloc(line, room *= 2);
      if (!more)
        break;
      line = more;
    }
  }
  if (!line || (length == 0 && !ended)) {
    free(line);
    ent_console_over = 1;
    return 0;
  }
  while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r'))
    length -= 1;
  ent_text *made = 0;
  if (length > 0 && (size_t)length <= UINT32_MAX) {
    made = ent_text_new((uint32_t)length);
    memcpy(made->bytes, line, (size_t)length);
  }
  free(line);
  return made;
#endif
}

bool ent_console_input_over(void) { return ent_console_over != 0; }

void ent_console_put_error(const ent_text *line) {
  fflush(ent_stdout());
  if (line)
    fwrite(line->bytes, 1, line->length, stderr);
  fputc('\n', stderr);
}

// The words the program was started with, kept as it starts: C libraries
// give `main`'s argc and argv to functions run before it (glibc, macOS);
// Windows keeps them in __argc and __argv.
static int ent_console_argc;
static char **ent_console_argv;
#if defined(_WIN32)
#include <stdlib.h>
static void ent_console_take_arguments(void) {
  if (!ent_console_argv) {
    ent_console_argc = __argc;
    ent_console_argv = __argv;
  }
}
#elif defined(__EMSCRIPTEN__)
#include <emscripten.h>
#include <stdlib.h>
// A page has no command line: its address's query is one, the parts
// between `&` the words (`page/?robots=1000&seed=7`). Nothing under
// Node.js, which has no address.
EM_JS(int, ent_console_query, (char *to, int room), {
  if (typeof location === 'undefined' || !location.search) return 0;
  var words;
  try { words = decodeURIComponent(location.search.slice(1)); }
  catch (e) { words = location.search.slice(1); }
  var bytes = new TextEncoder().encode(words);
  var count = Math.min(bytes.length, room - 1);
  HEAPU8.set(bytes.subarray(0, count), to);
  HEAPU8[to + count] = 0;
  return count;
});
static void ent_console_take_arguments(void) {
  static char words[4096];
  static char *argv[66];
  if (ent_console_argv)
    return;
  int count = ent_console_query(words, (int)sizeof words);
  argv[0] = "";
  ent_console_argc = 1;
  ent_console_argv = argv;
  for (char *at = words; count > 0 && *at && ent_console_argc < 65;) {
    while (*at == '&')
      at++;
    if (!*at)
      break;
    argv[ent_console_argc++] = at;
    while (*at && *at != '&')
      at++;
    if (*at)
      *at++ = 0;
  }
}
#else
__attribute__((constructor)) static void ent_console_started(int argc,
                                                             char **argv,
                                                             char **envp) {
  (void)envp;
  ent_console_argc = argc;
  ent_console_argv = argv;
}
static void ent_console_take_arguments(void) {}
#endif

int32_t ent_console_argument_count(void) {
  ent_console_take_arguments();
  return ent_console_argc > 1 ? ent_console_argc - 1 : 0;
}

const ent_text *ent_console_argument(int32_t n) {
  ent_console_take_arguments();
  if (n < 0 || n + 1 >= ent_console_argc || !ent_console_argv)
    return 0;
  const char *word = ent_console_argv[n + 1];
  size_t length = strlen(word);
  if (length == 0)
    return 0;
  ent_text *made = ent_text_new((uint32_t)length);
  memcpy(made->bytes, word, length);
  return made;
}

const ent_text *ent_console_environment_variable(const ent_text *name) {
#if defined(__EMSCRIPTEN__)
  (void)name;
  return 0;
#else
  uint32_t n = name ? name->length : 0;
  if (n == 0 || n > 4096 || memchr(name->bytes, 0, n))
    return 0;
  char key[4097];
  memcpy(key, name->bytes, n);
  key[n] = 0;
  const char *value = getenv(key);
  size_t length = value ? strlen(value) : 0;
  if (length == 0 || length > UINT32_MAX)
    return 0;
  ent_text *made = ent_text_new((uint32_t)length);
  memcpy(made->bytes, value, length);
  return made;
#endif
}

// The status `main` gives back (the program asks for it at its end).
static int32_t ent_console_status;
void ent_console_exit_status(int32_t code) { ent_console_status = code; }
int32_t ent_console_exit_code(void) { return ent_console_status; }
