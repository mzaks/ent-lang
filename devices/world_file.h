// A file in ENT_WORLD_DIR that a program's memory is mapped onto: the world
// (devices/memory.c), the texts fields hold (devices/text.c), what a
// process's partitions share (devices/ranks.c). Gone from the directory at
// once: the mapping keeps it while the program runs.
//
// On btrfs it is made without copy-on-write (as databases and disk images
// are, `chattr +C`), and so without compression and checksums, while it is
// still empty, which is when that can be said. This makes a fault rarer and
// does not mend it: a world written out to the file for lack of memory may
// come back without the last writes to some pages. On Linux 7.2.3, btrfs
// mounted with compress=zstd:3, one thread, a world of 440 MB in 150 MB said
// other things in 11 runs of 11 with copy-on-write and compression (the
// kernel's log had checksum errors for the file), and in 1 of 21 made so. In
// memory, or in the file with room for all of it, never. Not reproduced in
// plain C yet. A file system that does not know the flag says so, and
// nothing is lost.
#ifndef ENT_WORLD_FILE_H
#define ENT_WORLD_FILE_H
#include <stdlib.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif

// `path` ends in XXXXXX, as mkstemp wants it. The file, or -1.
static inline int ent_world_file(char *path) {
  int file = mkstemp(path);
  if (file < 0)
    return file;
  unlink(path);
#if defined(__linux__) && defined(FS_IOC_SETFLAGS) && defined(FS_NOCOW_FL)
  int flags = 0;
  if (ioctl(file, FS_IOC_GETFLAGS, &flags) == 0) {
    flags = (flags & ~FS_COMPR_FL) | FS_NOCOW_FL;
    (void)ioctl(file, FS_IOC_SETFLAGS, &flags);
  }
#endif
  return file;
}
#endif
