// The C of the module `files` (devices/files.ent).
#include "ent_extern.h"
#include "ent_files.h"

#include <dirent.h>
#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#include <direct.h>
#endif

int32_t ent_files_read_file(const ent_text126 *name, int32_t *count,
                            int32_t capacity, uint8_t *value) {
  char path[127];
  struct ent_file file;
  memcpy(path, name->bytes, name->length);
  path[name->length] = 0;
  *count = 0;
  if (!ent_file_open(path, &file))
    return -1;
  size_t kept = file.size < (size_t)capacity ? file.size : (size_t)capacity;
  memcpy(value, file.bytes, kept);
  *count = (int32_t)kept;
  int32_t size = file.size > INT32_MAX ? INT32_MAX : (int32_t)file.size;
  ent_file_close(&file);
  return size;
}

// (A path from a text of any length; false where it is too long.)
static bool ent_files_path(const ent_text *name, char *path, size_t room) {
  uint32_t length = name ? name->length : 0;
  if (length >= room)
    return false;
  memcpy(path, name ? name->bytes : "", length);
  path[length] = 0;
  return true;
}

const ent_text *ent_files_read_text(const ent_text *name) {
  char path[4096];
  struct ent_file file;
  if (!ent_files_path(name, path, sizeof path) || !ent_file_open(path, &file))
    return NULL;
  ent_text *text = NULL;
  if (file.size > 0 && file.size < UINT32_MAX) {
    text = ent_text_new((uint32_t)file.size);
    memcpy(text->bytes, file.bytes, file.size);
  }
  ent_file_close(&file);
  return text;
}

int64_t ent_files_file_size(const ent_text *name) {
  char path[4096];
  struct ent_file file;
  if (!ent_files_path(name, path, sizeof path) || !ent_file_open(path, &file))
    return -1;
  int64_t size = (int64_t)file.size;
  ent_file_close(&file);
  return size;
}

bool ent_files_write_file(const ent_text126 *name, int32_t count,
                          const uint8_t *value) {
  char path[127];
  memcpy(path, name->bytes, name->length);
  path[name->length] = 0;
  FILE *to = fopen(path, "wb");
  if (!to)
    return false;
  bool written = fwrite(value, 1, (size_t)count, to) == (size_t)count;
  return fclose(to) == 0 && written;
}

bool ent_files_write_bytes(const ent_text126 *name, int32_t count,
                           const uint8_t *value, int32_t first, int32_t wanted,
                           bool append) {
  char path[127];
  if (first < 0 || wanted < 0 || (int64_t)first + wanted > count)
    return false;
  memcpy(path, name->bytes, name->length);
  path[name->length] = 0;
  FILE *to = fopen(path, append ? "ab" : "wb");
  if (!to)
    return false;
  bool written = fwrite(value + first, 1, (size_t)wanted, to) == (size_t)wanted;
  return fclose(to) == 0 && written;
}

int32_t ent_files_read_bytes(const ent_text126 *name, int32_t *count,
                             int32_t capacity, uint8_t *value, int32_t first,
                             int32_t wanted) {
  char path[127];
  (void)capacity;
  if (first < 0 || wanted < 0 || (int64_t)first + wanted > *count)
    return -1;
  memcpy(path, name->bytes, name->length);
  path[name->length] = 0;
  // (As `write_bytes` writes it: where the program was started, or where
  // a whole path says; not looked for elsewhere.)
  FILE *from = fopen(path, "rb");
  if (!from)
    return -1;
  size_t got = fread(value + first, 1, (size_t)wanted, from);
  fclose(from);
  return (int32_t)got;
}

static int ent_files_by_name(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

// (One folder, there or made; false where it could not be.)
static bool ent_files_one_folder(const char *path) {
#ifdef _WIN32
  int made = _mkdir(path);
#else
  int made = mkdir(path, 0777);
#endif
  if (made == 0 || errno == EEXIST)
    return true;
  return false;
}

bool ent_files_make_folder(const ent_text *name) {
  char path[4096];
  if (!ent_files_path(name, path, sizeof path) || path[0] == 0)
    return false;
  // (Each folder on the way, then the folder itself.)
  for (char *at = path + 1; *at; at++) {
    if (*at == '/' || *at == '\\') {
      char was = *at;
      *at = 0;
      bool ok = ent_files_one_folder(path);
      *at = was;
      if (!ok)
        return false;
    }
  }
  return ent_files_one_folder(path);
}

int32_t ent_files_list_files(const ent_text126 *folder, int32_t *count,
                             int32_t capacity, uint8_t *value) {
  char path[127];
  memcpy(path, folder->bytes, folder->length);
  path[folder->length] = 0;
  *count = 0;
  DIR *open = opendir(path);
  if (!open)
    return -1;
  char **names = 0;
  int32_t found = 0, room = 0;
  for (struct dirent *entry; (entry = readdir(open));) {
    if (entry->d_name[0] == '.')
      continue;
    if (found == room) {
      room = room ? room * 2 : 64;
      names = realloc(names, sizeof(char *) * (size_t)room);
    }
    names[found++] = strdup(entry->d_name);
  }
  closedir(open);
  qsort(names, (size_t)found, sizeof(char *), ent_files_by_name);
  int32_t at = 0;
  for (int32_t i = 0; i < found; i++) {
    size_t length = strlen(names[i]);
    if (at + (int64_t)length + 1 <= capacity) {
      memcpy(value + at, names[i], length);
      value[at + length] = '\n';
      at += (int32_t)length + 1;
    }
    free(names[i]);
  }
  free(names);
  *count = at;
  return found;
}

// (Whether `path` is a folder.)
static bool ent_files_folder_at(const char *path) {
  struct stat about;
  return stat(path, &about) == 0 && S_ISDIR(about.st_mode);
}

bool ent_files_is_folder(const ent_text *name) {
  char path[4096];
  return ent_files_path(name, path, sizeof path) && ent_files_folder_at(path);
}

const ent_text *ent_files_folder_text(const ent_text *folder) {
  char path[4096];
  if (!ent_files_path(folder, path, sizeof path))
    return NULL;
  DIR *open = opendir(path);
  if (!open)
    return NULL;
  char **names = 0;
  int32_t found = 0, room = 0;
  size_t base = strlen(path);
  for (struct dirent *entry; (entry = readdir(open));) {
    if (entry->d_name[0] == '.')
      continue;
    if (found == room) {
      room = room ? room * 2 : 64;
      names = realloc(names, sizeof(char *) * (size_t)room);
    }
    // (A folder's name with "/" after it, by asking for what the path is.)
    size_t length = strlen(entry->d_name);
    char *name = malloc(length + 2);
    memcpy(name, entry->d_name, length + 1);
    char *whole = malloc(base + length + 2);
    memcpy(whole, path, base);
    size_t at = base;
    if (base && path[base - 1] != '/' && path[base - 1] != '\\')
      whole[at++] = '/';
    memcpy(whole + at, entry->d_name, length + 1);
    if (ent_files_folder_at(whole)) {
      name[length] = '/';
      name[length + 1] = 0;
    }
    free(whole);
    names[found++] = name;
  }
  closedir(open);
  qsort(names, (size_t)found, sizeof(char *), ent_files_by_name);
  size_t total = 0;
  for (int32_t i = 0; i < found; i++)
    total += strlen(names[i]) + 1;
  ent_text *text = NULL;
  if (total > 0 && total < UINT32_MAX) {
    text = ent_text_new((uint32_t)total);
    size_t at = 0;
    for (int32_t i = 0; i < found; i++) {
      size_t length = strlen(names[i]);
      memcpy(text->bytes + at, names[i], length);
      text->bytes[at + length] = '\n';
      at += length + 1;
    }
  }
  for (int32_t i = 0; i < found; i++)
    free(names[i]);
  free(names);
  return text;
}

bool ent_files_write_text(const ent_text *name, const ent_text *t) {
  char path[4096];
  if (!ent_files_path(name, path, sizeof path) || !path[0])
    return false;
  FILE *to = fopen(path, "wb");
  if (!to)
    return false;
  uint32_t length = t ? t->length : 0;
  bool written = fwrite(length ? t->bytes : "", 1, length, to) == length;
  return fclose(to) == 0 && written;
}

// The same, the file readable and writable by its owner alone (made so
// before its bytes are written, and so again where it was there).
bool ent_files_write_private(const ent_text *name, const ent_text *t) {
#ifdef _WIN32
  return ent_files_write_text(name, t);
#else
  char path[4096];
  if (!ent_files_path(name, path, sizeof path) || !path[0])
    return false;
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0)
    return false;
  bool written = fchmod(fd, 0600) == 0;
  uint32_t length = t ? t->length : 0;
  for (uint32_t at = 0; written && at < length;) {
    ssize_t n = write(fd, t->bytes + at, length - at);
    if (n > 0)
      at += (uint32_t)n;
    else if (!(n < 0 && errno == EINTR))
      written = false;
  }
  return close(fd) == 0 && written;
#endif
}

bool ent_files_rename_file(const ent_text *from, const ent_text *to) {
  char old[4096], made[4096];
  if (!ent_files_path(from, old, sizeof old) ||
      !ent_files_path(to, made, sizeof made) || !old[0] || !made[0])
    return false;
#ifdef _WIN32
  // (Windows renames onto no file that is there.)
  if (strcmp(old, made) != 0)
    remove(made);
#endif
  return rename(old, made) == 0;
}
