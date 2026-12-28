// The C of the module `listing` (listing.ent).
#include "ent_extern.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

// The list is the file `names`, a line for each picture: its name, how big
// the file is and when it was changed, with a byte 1 between them. Where
// every 256th line starts is in the file `marks`, eight bytes each. Both
// are written under other names, this program's alone, and take the place
// of those that are there when they are done.
#define PART (4 << 20) // so many bytes of lines are sorted at a time
#define PARTS 512
#define LINE 512
#define EVERY 256

static bool ent_listing_path(char *path, const ent_text *folder,
                             const char *name) {
  size_t length = folder ? folder->length : 0;
  if (length + strlen(name) + 2 > 4096)
    return false;
  if (length)
    memcpy(path, folder->bytes, length);
  path[length] = 0;
  if (length && name[0] && path[length - 1] != '/')
    strcat(path, "/");
  strcat(path, name);
  return true;
}

static bool ent_listing_is_picture(const char *name) {
  static const char *const kinds[] = {".png", ".jpg", ".jpeg",
                                      ".bmp", ".tga", ".gif"};
  const char *dot = strrchr(name, '.');
  if (name[0] == '.' || !dot)
    return false;
  for (size_t i = 0; i < sizeof kinds / sizeof *kinds; i++)
    if (strcasecmp(dot, kinds[i]) == 0)
      return true;
  return false;
}

static int ent_listing_order(const void *a, const void *b) {
  return strcmp(*(char *const *)a, *(char *const *)b);
}

static FILE *ent_listing_part(const ent_text *keep, int part, bool gone) {
  char name[64], path[4096];
  snprintf(name, sizeof name, "part%d.%ld", part, (long)getpid());
  if (!ent_listing_path(path, keep, name))
    return NULL;
  if (gone) {
    remove(path);
    return NULL;
  }
  return fopen(path, "w+b");
}

int64_t ent_listing_list_pictures(const ent_text *folder,
                                  const ent_text *keep) {
  char path[4096];
  if (!ent_listing_path(path, folder, ""))
    return -1;
  DIR *open = opendir(path[0] ? path : ".");
  if (!open)
    return -1;
  static FILE *parts[PARTS];
  static char *next[PARTS]; // each part's line that is up next
  int count = 0;
  int64_t lines = 0;
  bool ok = true;
  char *bytes = malloc(PART);
  char **starts = malloc(sizeof *starts * (PART / 8));
  size_t used = 0, held = 0;
  for (bool more = true; more && ok;) {
    struct dirent *entry = readdir(open);
    more = entry != NULL;
    if (more && !ent_listing_is_picture(entry->d_name))
      continue;
    // A part is full, or the last: in order, and out.
    if (held && (!more || used + LINE > PART || held == PART / 8)) {
      qsort(starts, held, sizeof *starts, ent_listing_order);
      FILE *part = count < PARTS ? ent_listing_part(keep, count, false) : NULL;
      if (!part) {
        ok = false;
        break;
      }
      for (size_t i = 0; i < held; i++)
        fprintf(part, "%s\n", starts[i]);
      rewind(part);
      parts[count++] = part;
      used = held = 0;
    }
    struct stat about;
    if (!more || fstatat(dirfd(open), entry->d_name, &about, 0) != 0 ||
        !S_ISREG(about.st_mode))
      continue;
    starts[held++] = bytes + used;
    used += 1 + (size_t)snprintf(bytes + used, LINE, "%s\x01%lld\x01%lld",
                                 entry->d_name, (long long)about.st_size,
                                 (long long)about.st_mtime);
  }
  closedir(open);
  free(starts);
  free(bytes);

  FILE *names = NULL, *marks = NULL;
  char made[2][64];
  snprintf(made[0], sizeof made[0], "names.%ld", (long)getpid());
  snprintf(made[1], sizeof made[1], "marks.%ld", (long)getpid());
  if (ok && ent_listing_path(path, keep, made[0]))
    names = fopen(path, "wb");
  if (names && ent_listing_path(path, keep, made[1]))
    marks = fopen(path, "wb");
  ok = ok && names && marks;
  for (int i = 0; i < count; i++) {
    next[i] = malloc(LINE);
    if (!fgets(next[i], LINE, parts[i]))
      next[i][0] = 0;
  }
  for (int64_t at = 0; ok;) {
    int least = -1;
    for (int i = 0; i < count; i++)
      if (next[i][0] && (least < 0 || strcmp(next[i], next[least]) < 0))
        least = i;
    if (least < 0)
      break;
    if (lines++ % EVERY == 0)
      ok = fwrite(&at, sizeof at, 1, marks) == 1;
    ok = fputs(next[least], names) >= 0 && ok;
    at += (int64_t)strlen(next[least]);
    if (!fgets(next[least], LINE, parts[least]))
      next[least][0] = 0;
  }
  for (int i = 0; i < count; i++) {
    free(next[i]);
    fclose(parts[i]);
    ent_listing_part(keep, i, true);
  }
  if (names && fclose(names) != 0)
    ok = false;
  if (marks && fclose(marks) != 0)
    ok = false;
  char to[4096];
  for (int i = 0; i < 2 && ok; i++)
    ok = ent_listing_path(path, keep, made[i]) &&
         ent_listing_path(to, keep, i ? "marks" : "names") &&
         rename(path, to) == 0;
  return ok ? lines : -2;
}

const ent_text *ent_listing_listed(const ent_text *keep, int64_t n) {
  char path[4096], line[LINE];
  int64_t at = -1;
  if (n < 0 || !ent_listing_path(path, keep, "marks"))
    return NULL;
  FILE *marks = fopen(path, "rb");
  if (!marks)
    return NULL;
  if (fseek(marks, (long)(n / EVERY * (int64_t)sizeof at), SEEK_SET) != 0 ||
      fread(&at, sizeof at, 1, marks) != 1)
    at = -1;
  fclose(marks);
  if (at < 0 || !ent_listing_path(path, keep, "names"))
    return NULL;
  FILE *names = fopen(path, "rb");
  if (!names)
    return NULL;
  bool there = fseek(names, (long)at, SEEK_SET) == 0;
  for (int64_t i = 0; there && i <= n % EVERY; i++)
    there = fgets(line, LINE, names) != NULL;
  fclose(names);
  if (!there)
    return NULL;
  size_t length = strcspn(line, "\x01");
  ent_text *name = ent_text_new((uint32_t)length);
  memcpy(name->bytes, line, length);
  return name;
}

uint64_t ent_listing_listed_hash(const ent_text *keep) {
  char path[4096], bytes[4096];
  uint64_t hash = 14695981039346656037u;
  if (!ent_listing_path(path, keep, "names"))
    return 0;
  FILE *names = fopen(path, "rb");
  if (!names)
    return 0;
  for (size_t got; (got = fread(bytes, 1, sizeof bytes, names)) > 0;)
    for (size_t i = 0; i < got; i++)
      hash = (hash ^ (unsigned char)bytes[i]) * 1099511628211u;
  fclose(names);
  return hash;
}
