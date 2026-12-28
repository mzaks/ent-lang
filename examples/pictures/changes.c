// The C of the module `changes` (changes.ent).
#include "ent_extern.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

// The state is in two files that are mostly holes: `places` with the
// picture a place shows (eight bytes, one more than its number; nought: its
// own), and `tags` with a picture's tags (a byte). They are made anew from
// the chapters and the log at every start, are this program's alone (their
// names are gone as soon as they are open) and go with it.
static struct {
  int places, tags, lock;
  bool mine;
  int64_t count;
  char folder[4000];
} ent_changes = {-1, -1, -1, false, 0, ""};

static void ent_changes_path(char *path, const char *name) {
  snprintf(path, 4096, "%s/%s", ent_changes.folder, name);
}

static int ent_changes_state(const char *what, int64_t size) {
  char path[4096], name[64];
  snprintf(name, sizeof name, "%s.%ld", what, (long)getpid());
  ent_changes_path(path, name);
  int file = open(path, O_RDWR | O_CREAT | O_EXCL, 0666);
  if (file >= 0)
    unlink(path);
  if (file >= 0 && ftruncate(file, size) != 0) {
    close(file);
    return -1;
  }
  return file;
}

bool ent_changes_changes_open(const ent_text *folder, int64_t count) {
  if (!folder || folder->length >= sizeof ent_changes.folder)
    return false;
  memcpy(ent_changes.folder, folder->bytes, folder->length);
  ent_changes.folder[folder->length] = 0;
  if (mkdir(ent_changes.folder, 0777) != 0 && errno != EEXIST)
    return false;
  if (ent_changes.places >= 0)
    close(ent_changes.places);
  if (ent_changes.tags >= 0)
    close(ent_changes.tags);
  if (ent_changes.lock >= 0)
    close(ent_changes.lock);
  char path[4096];
  ent_changes_path(path, "lock");
  ent_changes.lock = open(path, O_RDWR | O_CREAT, 0666);
  ent_changes.mine = ent_changes.lock >= 0 &&
                     flock(ent_changes.lock, LOCK_EX | LOCK_NB) == 0;
  ent_changes.count = count;
  ent_changes.places = ent_changes_state("places", count * 8);
  ent_changes.tags = ent_changes_state("tags", count);
  return ent_changes.places >= 0 && ent_changes.tags >= 0;
}

bool ent_changes_changes_mine(void) { return ent_changes.mine; }

int64_t ent_changes_shows(int64_t place) {
  int64_t shown = 0;
  if (place >= 0 && place < ent_changes.count &&
      pread(ent_changes.places, &shown, 8, place * 8) == 8 && shown > 0)
    return shown - 1;
  return place;
}

void ent_changes_set_shows(int64_t place, int64_t picture) {
  int64_t shown = picture == place ? 0 : picture + 1;
  if (place >= 0 && place < ent_changes.count &&
      pwrite(ent_changes.places, &shown, 8, place * 8) != 8)
    perror("changes");
}

int64_t ent_changes_tags_of(int64_t picture) {
  uint8_t tags = 0;
  if (picture < 0 || picture >= ent_changes.count ||
      pread(ent_changes.tags, &tags, 1, picture) != 1)
    return 0;
  return tags;
}

void ent_changes_set_tags(int64_t picture, int64_t tags) {
  uint8_t byte = (uint8_t)tags;
  if (picture >= 0 && picture < ent_changes.count &&
      pwrite(ent_changes.tags, &byte, 1, picture) != 1)
    perror("changes");
}

int32_t ent_changes_next_moved(int64_t x, int64_t y, int32_t size,
                               int64_t wide, int32_t from) {
  int64_t row[512];
  for (int32_t i = from < 0 ? 0 : from; i < size * size;) {
    int32_t column = i % size, some = size - column;
    if (some > 512)
      some = 512;
    int64_t place = (y + i / size) * wide + x + column;
    if (place >= ent_changes.count)
      return size * size;
    ssize_t got = pread(ent_changes.places, row, (size_t)some * 8, place * 8);
    for (int32_t j = 0; j < got / 8; j++)
      if (row[j] > 0)
        return i + j;
    i += some;
  }
  return size * size;
}

// An entry in a file.
struct ent_changes_entry {
  int64_t step, key, value, was;
  int64_t kind;
};

static bool ent_changes_put(FILE *file, int32_t first, int32_t count,
                            const int64_t *step, const uint8_t *kind,
                            const int64_t *key, const int64_t *value,
                            const int64_t *was) {
  for (int32_t i = first; i < count; i++) {
    struct ent_changes_entry entry = {step[i], key[i], value[i], was[i],
                                      kind[i]};
    if (fwrite(&entry, sizeof entry, 1, file) != 1)
      return false;
  }
  return true;
}

static int32_t ent_changes_get(FILE *file, int32_t capacity, int64_t *step,
                               uint8_t *kind, int64_t *key, int64_t *value,
                               int64_t *was) {
  struct ent_changes_entry entry;
  int32_t count = 0;
  while (count < capacity && fread(&entry, sizeof entry, 1, file) == 1) {
    step[count] = entry.step;
    kind[count] = (uint8_t)entry.kind;
    key[count] = entry.key;
    value[count] = entry.value;
    was[count] = entry.was;
    count++;
  }
  return count;
}

bool ent_changes_chapter_write(int32_t n, int32_t count, const int64_t *step,
                               const uint8_t *kind, const int64_t *key,
                               const int64_t *value, const int64_t *was) {
  char name[32], path[4096];
  snprintf(name, sizeof name, "chapter%d", n);
  ent_changes_path(path, name);
  FILE *file = fopen(path, "wb");
  if (!file)
    return false;
  bool ok = ent_changes_put(file, 0, count, step, kind, key, value, was);
  return fclose(file) == 0 && ok;
}

bool ent_changes_chapter_read(int32_t n, int32_t *count, int32_t capacity,
                              int64_t *step, uint8_t *kind, int64_t *key,
                              int64_t *value, int64_t *was) {
  char name[32], path[4096];
  snprintf(name, sizeof name, "chapter%d", n);
  ent_changes_path(path, name);
  *count = 0;
  FILE *file = fopen(path, "rb");
  if (!file)
    return false;
  *count = ent_changes_get(file, capacity, step, kind, key, value, was);
  fclose(file);
  return true;
}

// (The log's file: how many chapters come before it, and its entries.)
bool ent_changes_log_write(int32_t rows, const int64_t *step,
                           const uint8_t *kind, const int64_t *key,
                           const int64_t *value, const int64_t *was,
                           int32_t count, int32_t chapters) {
  char path[4096], made[4096];
  int64_t before = chapters;
  ent_changes_path(path, "log");
  ent_changes_path(made, "log.new");
  FILE *file = fopen(made, "wb");
  if (!file)
    return false;
  bool ok = fwrite(&before, sizeof before, 1, file) == 1 &&
            ent_changes_put(file, 0, count < rows ? count : rows, step, kind,
                            key, value, was);
  return fclose(file) == 0 && ok && rename(made, path) == 0;
}

bool ent_changes_log_add(int32_t rows, const int64_t *step,
                         const uint8_t *kind, const int64_t *key,
                         const int64_t *value, const int64_t *was,
                         int32_t first) {
  char path[4096];
  ent_changes_path(path, "log");
  FILE *file = fopen(path, "ab");
  if (!file)
    return false;
  bool ok = true;
  if (ftell(file) == 0) {
    int64_t before = 0;
    ok = fwrite(&before, sizeof before, 1, file) == 1;
  }
  ok = ok && ent_changes_put(file, first, rows, step, kind, key, value, was);
  return fclose(file) == 0 && ok;
}

int32_t ent_changes_log_read(int32_t *count, int32_t capacity, int64_t *step,
                             uint8_t *kind, int64_t *key, int64_t *value,
                             int64_t *was) {
  char path[4096];
  int64_t before = 0;
  *count = 0;
  ent_changes_path(path, "log");
  FILE *file = fopen(path, "rb");
  if (!file)
    return 0;
  if (fread(&before, sizeof before, 1, file) == 1)
    *count = ent_changes_get(file, capacity, step, kind, key, value, was);
  fclose(file);
  return (int32_t)before;
}
