#ifndef ENT_WORLD_H
#define ENT_WORLD_H

#include "Ent/EntOps.h"
#include "Ent/Structure.h"

#include <optional>

#include "llvm/ADT/DenseMap.h"

namespace mlir::ent {

/// One field of one component in one archetype's table, the presence of
/// an optional component, or a stamp.
struct WorldColumn {
  StringAttr component;
  /// Empty for the presence byte of an optional component.
  StringAttr field;
  Type type;
  /// Byte offset of the column's first element in the world arena.
  uint64_t offset;
  /// For a stamp column (i64 ticks): which stamp; `component` is the
  /// stamp's and `field` is empty.
  std::optional<Stamp> stamp = std::nullopt;

  bool isStamp() const { return stamp.has_value(); }
  bool isPresence() const { return !stamp && field.getValue().empty(); }
};

/// A move of entities out of an archetype, into `target`, caused by adding
/// or removing `component`.
struct WorldMove {
  ArchetypeOp target;
  StringAttr component;
  bool add;
  /// The action code pending rows use for this move (despawn is 0).
  unsigned code;
  /// For an add: one column per field of the component, holding the values
  /// to initialise it with, by pending slot.
  SmallVector<WorldColumn> values;
};

struct WorldArchetype {
  ArchetypeOp op;
  int64_t capacity;
  /// Position of the archetype's entity count in the counts array.
  unsigned index;
  SmallVector<WorldColumn> columns;
  /// The id of the entity in each row (i64).
  uint64_t idOffset = 0;
  /// For an archetype that some query despawns from or moves entities out
  /// of: the rows to remove at the end of such a query (one i32 per slot of
  /// capacity) and where their number is kept. Zero if there is none.
  uint64_t pendingOffset = 0;
  uint64_t pendingCountOffset = 0;
  /// With moves: what to do with each pending row (0 despawn, otherwise a
  /// move's code), one i32 per slot.
  uint64_t pendingActionOffset = 0;
  SmallVector<WorldMove> moves;
  /// On many ranks: the component and field its rows are placed by
  /// (`distribute Colony by number`); null where it is copied on every
  /// rank, as on one.
  StringAttr distributeComponent, distributeField;
  /// Of a distributed archetype: this rank's stretch of its rows, the
  /// first and the one after the last (i64 each), from when its entities
  /// are placed; before that the last is the largest i64, so that every
  /// row is this rank's (see lowerMain). Not saved.
  uint64_t rankFirstOffset = 0;
  uint64_t rankEndOffset = 0;
  /// Built for partitions (`ent.partitions`), of a declared distributed
  /// archetype: the rows of each partition, which has rows
  /// [p * partitionRows, p * partitionRows + count of p); `capacity` is
  /// all of them. And where the count of each partition is kept (i64 each,
  /// on every rank).
  int64_t partitionRows = 0;
  uint64_t partitionCountsOffset = 0;
  bool isPartitioned() const { return partitionRows != 0; }

  bool hasPending() const { return pendingOffset != 0; }
  /// Distributed without being declared so: a `for` over it goes over a
  /// distributed archetype too, so its rows are cut into as many even
  /// stretches as there are ranks (the runtime's own placement).
  bool distributedByRows = false;
  bool isDistributed() const {
    return bool(distributeField) || distributedByRows;
  }

  /// For an archetype holding entities of a tree declared `sorted` (its
  /// rows are kept with the entities without a parent first, then the
  /// others by their depth in the tree, so every parent's depth is before
  /// its children's): the relation; in the header (i64) how many entities
  /// have no parent; and for sorting, the row each row goes to (i32) and a
  /// copy of every column (in the order of `columns`) and of the ids.
  ///
  /// `levelStart` has, per depth d from 1 (i32), the first row of that
  /// depth; the entry after the last depth is the number of rows.
  ///
  /// Where the tree lives in this archetype alone, the others are in the
  /// order the tree lists them, every parent before its children and the
  /// children of one parent next to each other, in their parents' order.
  /// Each row has the row of its parent (i32, -1 for none) and the rows
  /// its children are in, from `childBegin` to `childEnd` (i32; equal for
  /// none).
  ///
  /// Where it lives in several, each row has its parent's packed location
  /// (archetype and row, at the width of a location).
  StringAttr sortedBy;
  uint64_t rootCountOffset = 0;
  uint64_t parentRowOffset = 0;
  uint64_t parentLocationOffset = 0;
  uint64_t childBeginOffset = 0;
  uint64_t childEndOffset = 0;
  /// Where the tree is in several archetypes and a reactive query follows
  /// events down it (see WorldLayout::cascadeFollowsEvents): per row its
  /// children's rows in each of the tree's archetypes, in their order
  /// (begin and end, i32; both 0 for none), and a mark per row (a bit, in
  /// i64 words; all 0 between queries). The children's rows also where a
  /// query adds into ancestors along the tree, for its parallel form.
  SmallVector<std::pair<uint64_t, uint64_t>, 2> childRangeOffsets;
  uint64_t marksOffset = 0;
  int64_t markWords() const { return (capacity + 63) / 64; }
  /// Where the tree is in several archetypes and its children are in an
  /// order: per row the id of the sibling before (no entity for none).
  uint64_t beforeIdOffset = 0;
  /// And of the sibling after.
  uint64_t afterIdOffset = 0;
  /// Where a reactive query has a trigger up the tree: per row the tick
  /// at which its entity was last connected (i64), a copy of what the
  /// relation keeps per entity key, made where the rows are put in order,
  /// which every connect has done before a query runs.
  uint64_t connectedRowOffset = 0;
  uint64_t levelStartOffset = 0;
  int64_t levelCapacity = 0;
  uint64_t newRowOffset = 0;
  SmallVector<uint64_t> columnScratchOffsets;
  uint64_t idScratchOffset = 0;

  bool isSorted() const { return static_cast<bool>(sortedBy); }

  /// The sorted index (`index Name of C by key clustered`, a buffer) whose
  /// order the archetype's rows are kept in, or null: its rows move into
  /// that order where the index is made (see ent.cluster), through
  /// `newRowOffset` and the scratch columns, as a sorted tree's do.
  StringAttr clusteredBy;
  bool isClustered() const { return static_cast<bool>(clusteredBy); }

  /// The move for adding or removing `component`, or null.
  const WorldMove *findMove(StringAttr component, bool add) const;

  /// The column of `component`.`field` (or its presence, for an empty
  /// field), or null.
  const WorldColumn *find(StringAttr component, StringAttr field) const;
  /// The column holding `stamp`, or null if the archetype does not store
  /// it.
  const WorldColumn *findStamp(const Stamp &stamp) const;
};

/// One field of a resource: stored once.
struct WorldResourceField {
  StringAttr field;
  Type type;
  /// Byte offset of the field in the world arena.
  uint64_t offset;
};

struct WorldResource {
  ResourceOp op;
  SmallVector<WorldResourceField> fields;

  /// The field named `field`, or null.
  const WorldResourceField *find(StringAttr field) const;
};

/// The values one `ent.apply` sends from the entities of one archetype: a
/// target id and a value per row. A row whose entity sent nothing holds the
/// all-ones id (`ENT_NO_ENTITY`). An `ent.accumulate` uses the same buffers;
/// its ids only say whether the row sent a value (0) or not.
struct WorldApplyBuffer {
  /// Index of the source archetype.
  unsigned archetype;
  uint64_t idOffset;
  uint64_t valueOffset;
};

/// The buffers of one `ent.apply`, one per archetype its query matches.
/// An apply inside `ent.edges` sends a value per edge: its per-row ids
/// only say whether the row ran the edge loop (0) or not, and the target
/// ids and values are kept per edge, at the edge's position in the loop's
/// order (the sorted table for `out`, the index by target for `in`).
struct WorldApply {
  Type type;
  SmallVector<WorldApplyBuffer> buffers;
  /// For an apply inside `ent.edges`: per edge, a target id and a value.
  uint64_t edgeIdOffset = 0;
  uint64_t edgeValueOffset = 0;
  int64_t edgeCapacity = 0;

  /// The buffer for source archetype `archetype` (its index).
  const WorldApplyBuffer &find(unsigned archetype) const;
};

/// The edges of one relation: a table of at most `capacity` edges (source
/// id, target id, a column per field), the first `count` of which are
/// sorted by one end, so the edges of the entity with key k at that end
/// are those from `sorted[k]` to `sorted[k + 1]` (compressed sparse rows).
/// Keys are entity slots, or for row ids the id itself (see
/// WorldLayout::entityKeys). The table is sorted by source, or by target
/// where the program visits only incoming edges, so that every edge loop
/// reads its edges' columns in order. Where the program visits edges both
/// ways, `index` holds the offsets by target and `indexEdges` the positions
/// of those edges in the table. Either way an entity's edges are in the
/// same order: by source, then in the order they were connected.
///
/// `ent.connect` appends after `count` and marks the relation unclean
/// (`clean` 0, which is also how a new world starts); disconnects mark
/// edges dead. Sorting again (a stable counting sort, through the scratch
/// columns) drops dead edges and those whose source or target is no
/// longer alive, and makes the relation clean.
///
/// A tree is sorted by source and has the index by target: an entity's
/// parent is the target of its one edge, its children are the sources of
/// the edges to it. Sorting keeps the last edge connected from each source
/// and lists the entities that have a parent in `order`, parents before
/// their children (breadth first from the entities without a parent); an
/// entity on a cycle would never be listed, which stops the program.
///
/// A tree that is not `sorted` is linked instead: it has no table of
/// edges. Every entity key has a slot for the one edge from its entity:
/// the source's id (all ones for none; an edge is its entity's if it
/// holds the entity's id), the target's, and the fields. `sourceOffset`,
/// `targetOffset`, `fields` and `deadOffset` are those columns, of
/// `slots` elements. The edges to an entity are a list through the slots
/// of their sources, in the order they were connected (links are a key
/// and one, 0 for none): first and last child and their number per key,
/// next and previous sibling per slot. The entities with a parent are in
/// `order` as for any tree, parents before their children, with their
/// parents' ids next to them; `position` has where each key's is (and
/// one). Connecting keeps all of it as it goes: a new leaf goes to the
/// list's end, an entity put under one that is before it has its parent's
/// id changed in place, and one put under a later entity goes to the end
/// with everything below it, leaving entries of all ones behind. Where
/// the list has no room for that, and for a disconnect or a host's
/// connect, the relation is marked unclean; unclean, it is built
/// again from the slots: dead edges dropped, children by key, and the
/// list by key with every entity's ancestors put before it.
struct WorldRelation {
  RelationOp op;
  int64_t capacity;
  /// Elements of the edge columns: `capacity`, or for a linked tree the
  /// number of entity keys.
  int64_t slots = 0;
  bool linked = false;
  uint64_t firstChildOffset = 0;
  uint64_t lastChildOffset = 0;
  uint64_t childCountOffset = 0;
  uint64_t nextSiblingOffset = 0;
  uint64_t previousSiblingOffset = 0;
  uint64_t positionOffset = 0;

  /// In the header (i64): the number of edges, and whether the sorted
  /// table and offsets are current.
  uint64_t countOffset = 0;
  uint64_t cleanOffset = 0;
  uint64_t sourceOffset = 0;
  uint64_t targetOffset = 0;
  /// One column per field; `component` is the relation's name.
  SmallVector<WorldColumn> fields;
  /// One i8 per edge, 1 once disconnected; 0 if nothing disconnects.
  uint64_t deadOffset = 0;
  /// Width of an offset or edge position: 32 or 64 bits.
  unsigned offsetBits = 32;
  /// Whether the table is sorted by target rather than by source.
  bool byTarget = false;
  /// Offsets by the end the table is sorted by, entityKeys + 1 of them.
  uint64_t sortedOffset = 0;
  /// By target, if the program visits edges both ways: offsets and the
  /// table positions of the edges. Then a sort also leaves in the scratch
  /// columns the edges' sources and targets, and the fields no edge loop
  /// writes (`copied`, one for each of `fields`), in the order of the
  /// index: a loop over the edges into an entity reads those in turn and
  /// goes to the edge's own place only for a field it writes, one it
  /// disconnects, or a field that is written elsewhere.
  uint64_t indexOffset = 0;
  uint64_t indexEdgesOffset = 0;
  SmallVector<bool> copied;
  /// Kept in order where few edges change (devices/edges.c), for a
  /// relation that systems connect or disconnect (not a tree): each key's
  /// run of edges ends at `ends` (and in the index at `indexEnds`), with
  /// room after it up to the next run; `slot` is each edge's position in
  /// the index; `mends` (three i64s) how many edges changed since the last
  /// sort anew, why the last mending did not, and how much mending moved
  /// to make room since (devices/edges.c).
  uint64_t endsOffset = 0;
  uint64_t indexEndsOffset = 0;
  /// An index of the relation by a field of its edges, or by their other
  /// ends (`source`, `target`): each key's run of edges, of the table or
  /// of the index by target (`table`), in that order, as positions in the
  /// run's array (`orderOffset`, as many as it has); `cleanOffset` (an
  /// i64) is 1 where it is current. A sort of the relation and a write of
  /// the field make it old; a query that reads it makes it again first.
  struct EdgeOrder {
    StringAttr field;
    bool table;
    uint64_t orderOffset, cleanOffset;
  };
  SmallVector<EdgeOrder> orders;
  const EdgeOrder *findOrder(StringRef field, bool table) const {
    for (const EdgeOrder &order : orders)
      if (order.field.getValue() == field && order.table == table)
        return &order;
    return nullptr;
  }
  /// Whether a loop over the edges into an entity goes to an edge's own
  /// place (it writes a field of it, disconnects it, or reads a field that
  /// has no copy): only then are the index's positions, and `slot`, kept
  /// where it is mended.
  bool positions = false;
  uint64_t slotOffset = 0;
  /// Seven i64s of devices/edges.c's (SPEC_MENDS).
  uint64_t mendsOffset = 0;
  /// For sorting: a cursor per key and a copy of every column.
  uint64_t cursorOffset = 0;
  uint64_t sourceScratchOffset = 0;
  uint64_t targetScratchOffset = 0;
  SmallVector<uint64_t> fieldScratchOffsets;
  /// For a tree: the ids of the entities with a parent, parents before
  /// children (one per edge), next to each its parent's id, and in the
  /// header (i64) how many.
  bool tree = false;
  /// For a tree `ordered by`: the component and the field (an integer)
  /// that the children of an entity are ordered by; null otherwise.
  StringAttr orderComponent, orderField;
  bool isOrdered() const { return static_cast<bool>(orderComponent); }
  /// And per entity key the number of its connect (i64; the count of all
  /// connects so far after them): children with the same order are in
  /// the order they were connected.
  uint64_t sequenceOffset = 0;
  /// And, while the tree's order is made, per entity key what it is
  /// ordered by (i64): read once from the entity, compared many times.
  uint64_t orderKeysOffset = 0;
  uint64_t orderOffset = 0;
  uint64_t orderParentOffset = 0;
  /// For a sorted tree, in the header (i64): how many edges the table had
  /// when it was last sorted. Those are in order, with the offsets by
  /// source for them; a connect of an entity that has one of them sets it
  /// in place.
  uint64_t sortedCountOffset = 0;
  /// For a linked tree where ids are not rows: next to each entity in the
  /// list its packed location and its parent's, so a walk of the list
  /// goes to their rows without the entity table; and in the header (i64)
  /// whether those are stale, which they are once a row of an archetype
  /// that can hold the tree's entities has moved. Stale, they are read
  /// from the entity table again where the relation is next looked over.
  uint64_t orderLocationOffset = 0;
  uint64_t orderParentLocationOffset = 0;
  uint64_t staleOffset = 0;
  bool hasLocations() const { return orderLocationOffset != 0; }
  /// Where a reactive query has a trigger up this tree: per entity key the
  /// tick at which the entity was last given an edge (i64, 0 for never),
  /// and after those the tick of the latest connect of any entity, by
  /// which a query knows whether to look at them at all.
  uint64_t connectedOffset = 0;
  /// For a tree some query goes through in an order it works out (`dfs`,
  /// or `bfs` where the tree's list is not by depth): the entities in
  /// that order and next to each its parent (ids; no parent for an entity
  /// without one), four for every edge the tree may have (depth first
  /// takes two, with the entities without a parent; breadth first is made
  /// from that in the other two), and per entity key two numbers to work
  /// it out with (i64).
  uint64_t walkOrderOffset = 0;
  uint64_t walkParentsOffset = 0;
  uint64_t walkSizesOffset = 0;
  uint64_t walkCursorsOffset = 0;
  /// And which order that is (i64: 0 for none, as when the tree has
  /// changed since; 1 depth first with parents first, 2 with children
  /// first, 3 breadth first) and how many entities it has (i64): an
  /// order is kept until the tree changes.
  uint64_t walkStateOffset = 0;
  /// And per entity key where the entity is in that order (i64, -1 if it
  /// is not), for the queries that follow events in it.
  uint64_t walkPlacesOffset = 0;
  int64_t walkCapacity() const { return 4 * capacity; }
  /// Whether a query in the order `traversal` works the order out, rather
  /// than going through the tree as it is stored.
  bool walksInOrder(StringRef traversal) const {
    return traversal == "dfs" ||
           (traversal == "bfs" && linked && !isOrdered());
  }
  /// For a tree sorted in several archetypes: next to each entity of the
  /// list where its row is and where its parent's is (packed locations),
  /// as the sort left them, for going through a deep tree by its list.
  uint64_t rowOrderOffset = 0;
  uint64_t rowOrderParentOffset = 0;
  /// Where a reactive query has a trigger before or after this tree: per
  /// entity key the tick at which the entity last got another sibling
  /// before it or after it (i64), and, while the tree's order is made,
  /// the siblings each had before and after (links).
  uint64_t siblingTicksOffset = 0;
  uint64_t siblingsBeforeOffset = 0;
  uint64_t siblingsAfterOffset = 0;
  /// Where a reactive query has a trigger down this tree: per entity key
  /// the tick at which the entity last gained or lost a child (i64).
  uint64_t childTicksOffset = 0;
  /// With either: a ring of the last `kTouched` entities that got other
  /// children or siblings (ids), the tick of each (i64), and how many
  /// there have been ever and the tick of the newest the ring has lost
  /// (i64 each). A query that follows events goes to those since its
  /// last run, or through everything if one of them is lost.
  /// In a sorted tree, where the order of the rows is all there is, both
  /// are found out when the rows are put in order: per entity key how
  /// many children it had then (i64), and which siblings before and
  /// after (ids).
  uint64_t childCountsOffset = 0;
  uint64_t siblingIdsBeforeOffset = 0;
  uint64_t siblingIdsAfterOffset = 0;
  /// For a tree without links that some trigger's way goes up to the
  /// nearest ancestor with some components: room to go down it from an
  /// entity, a place per entity key (keys, i64).
  uint64_t reachStackOffset = 0;
  static constexpr int64_t kTouched = 256;
  uint64_t touchedOffset = 0;
  uint64_t touchedTicksOffset = 0;
  uint64_t touchedStateOffset = 0;
  /// For a tree that a reactive query follows events down (see
  /// cascadeFollowsEvents): a bit per element of a linked tree's list, or
  /// per row of the one archetype a sorted tree is stored in, in i64
  /// words, set for the entities such a query has yet to look at. All are
  /// 0 between queries.
  uint64_t marksOffset = 0;
  int64_t markBits = 0;
  int64_t markWords() const { return (markBits + 63) / 64; }
  /// Elements of the list: an edge each, or for a linked tree twice that,
  /// which leaves room for the entries of entities that moved to its end
  /// (their old ones are all ones, and skipped) before it is made again.
  int64_t orderCapacity = 0;
  /// The indices of the archetypes a `sorted` tree keeps in its order, and
  /// in the header (i64) the depth of the tree: of its deepest entity,
  /// where an entity without a parent has 0.
  SmallVector<unsigned, 2> sortedArchetypes;
  uint64_t depthOffset = 0;
  /// The one archetype the tree lives in, or -1.
  int sortedArchetype() const {
    return sortedArchetypes.size() == 1 ? int(sortedArchetypes.front()) : -1;
  }
  /// The component the sources (0) and the targets (1) are trusted to
  /// have for as long as an edge exists (see getTrustedEndpoint), decided
  /// for the program as it was written: lowering takes the ops that
  /// decide it away, system by system.
  FlatSymbolRefAttr trusted[2];
  FlatSymbolRefAttr getTrusted(bool target) const { return trusted[target]; }
  uint64_t orderCountOffset = 0;

  bool hasIndex() const { return indexOffset != 0; }
  /// Whether the edges' copies in the order of the index are kept (see
  /// indexOffset).
  bool hasCopies() const { return hasIndex() && !linked; }
  /// Whether its runs end at `ends` (see endsOffset).
  bool mended() const { return endsOffset != 0; }
  /// Whether a loop visiting incoming (`in`) or outgoing edges reads the
  /// table in order, rather than through the index.
  bool isSorted(bool in) const { return in == byTarget; }
  /// The column of `field`, or null.
  const WorldColumn *find(StringAttr field) const;
};

/// The edges one `ent.connect` inside a query adds, from the entities of
/// each archetype the query matches: per row a source id (all ones if the
/// row added none), a target id and the field values.
struct WorldConnect {
  struct Buffer {
    unsigned archetype;
    uint64_t sourceOffset;
    uint64_t targetOffset;
    SmallVector<uint64_t> valueOffsets;
  };
  SmallVector<Buffer> buffers;

  const Buffer &find(unsigned archetype) const;
};

/// A buffer's storage: how many rows it has (an i64 in the header) and a
/// column per field, `rows` values each: its capacity, or the power of two
/// at or above it where an `!ent.index_of` reads it (`kIndexedAttr`).
struct WorldBuffer {
  Operation *op;
  int64_t capacity;
  int64_t rows;
  uint64_t countOffset = 0;
  /// A set (see kSetAttr): its rows are the words of its bits.
  bool set = false;
  /// A family of sets (kSetPartsAttr): how many, each `capacity / parts`
  /// words; else 1.
  int64_t parts = 1;
  /// One column per field; `component` is the buffer's name.
  SmallVector<WorldColumn> fields;
  /// Of a buffer whose rows a `for` writes, or reads through a window (0
  /// where none does): whether an entity of its last run wrote outside its
  /// own rows, or went outside its window. Not saved.
  uint64_t clashOffset = 0;
  /// Of a buffer with windows that entities take (`ent.buffer.claim`, 0
  /// where it has none): the number of the last run of such a `for`, the
  /// CPU's; and for each row of its room which entity of which run took it
  /// (the run above 32 bits, the entity's id below), in each world (the
  /// GPU's has its own). Zero at first; not saved.
  uint64_t runOffset = 0;
  uint64_t ownerOffset = 0;
  /// Of a buffer that a `for` takes windows of and also reads by its
  /// name: of each field it reads so, the rows as they were before the
  /// `for` took them (copied as they are taken), which those reads give of
  /// a row taken in the run. Not saved.
  SmallVector<WorldColumn> before;
  /// Of a buffer whose rows a `for` writes or takes as windows: on many
  /// ranks, the least and the most row this rank's entities wrote in the
  /// last such `for` (i64 each; none: the least above the most), which it
  /// gives the other ranks when the `for` ends (devices/ranks.c). Not
  /// saved.
  uint64_t rankLowOffset = 0;
  uint64_t rankHighOffset = 0;

  /// The column of `field`, or null; of `field` as it was before (see
  /// `before`), or null.
  const WorldColumn *find(StringRef field) const;
  const WorldColumn *findBefore(StringRef field) const;
};

/// The rows one `ent.append` inside a query adds, from the entities of
/// each archetype the query matches: per row a byte that says whether the
/// row added one, and the values.
struct WorldAppend {
  struct Slots {
    unsigned archetype;
    uint64_t sentOffset;
    SmallVector<uint64_t> valueOffsets;
  };
  SmallVector<Slots> slots;

  const Slots &find(unsigned archetype) const;
};

/// The event log of one observed stamp: (entity id, tick) entries, one per
/// entity whose stamp an event set to a new tick, so that a reactive query
/// can visit the entities with events instead of scanning every row.
///
/// The log is split into segments, each a ring of its own with its own
/// count of entries ever appended (on a cache line of its own). An event at
/// row r of an archetype holding n entities goes to segment r * segments /
/// n: the threads of a parallel loop, each running a contiguous range of
/// rows, mostly append to segments of their own, and an atomic add keeps
/// the few shared at range boundaries correct. A query that finds more
/// entries in some segment than it holds since it last read it (it was
/// overwritten) scans instead.
struct WorldLog {
  /// Entries in all (a power of two); 0 if the stamp has no log.
  int64_t capacity = 0;
  /// Segments (a power of two) and entries per segment.
  int64_t segments = 0;
  int64_t segmentCapacity = 0;
  /// The rings, segment after segment: ids at the id width, ticks as i64.
  uint64_t idsOffset = 0;
  uint64_t ticksOffset = 0;
  /// In the header, per segment on a cache line: the number of entries ever
  /// appended (i64), right after it the smallest position of the log's
  /// readers (but those that have lost an event), and then the count as the last event left it that found the
  /// segment full for that reader and was not appended. A reader whose
  /// position is before that has lost an event. The fourth number is 1
  /// from such an event until a reader has finished with the log: lost
  /// events in between need not be told again.
  uint64_t countsOffset = 0;
  /// In the header: where each segment ended when its current reader
  /// started (one i64 per segment). Readers never run concurrently.
  uint64_t endsOffset = 0;
  /// Per reactive query reading the log: where its positions (one i64 per
  /// segment) are in the header.
  SmallVector<uint64_t> readerOffsets;
  static constexpr int64_t kMaxSegments = 64;
  static constexpr int64_t kMinSegmentCapacity = 64;
  static constexpr int64_t kSegmentStride = 64;

  bool exists() const { return capacity != 0; }
  /// Header offsets of a segment's count and slowest reader's position.
  uint64_t countOffset(int64_t segment) const {
    return countsOffset + segment * kSegmentStride;
  }
  uint64_t slowestOffset(int64_t segment) const {
    return countOffset(segment) + 8;
  }
};

/// How entity ids and their bookkeeping are laid out, chosen from the
/// capacities and from which structural changes the program makes:
///
/// - Rows: nothing despawns or moves and no archetype is sorted by a tree,
///   so an entity keeps its row forever and its id is `archetype << rowBits
///   | row`. No entity table, no id column.
/// - Slots: entities move but never die, so slots are never reused; an id
///   is a slot of the entity table, which holds only locations.
/// - Generational: entities die and slots are reused; an id is
///   `generation << slotBits | slot`, and the table holds a generation per
///   slot besides the location. Freed slots are chained through their
///   locations.
///
/// A location packs `archetype << rowBits | row`. Ids are 32 bits wide when
/// that leaves enough generation bits (the module attribute
/// `ent.min_generation_bits`, 8 by default), 64 otherwise or when the
/// module attribute `ent.entity_id_bits = 64` asks for it.
struct EntityScheme {
  enum Kind { Rows, Slots, Generational };
  Kind kind = Generational;
  /// Width of an id: its storage in id columns, relation fields and the C
  /// API.
  unsigned idBits = 64;
  unsigned slotBits = 32;
  /// Bits of the generation that are used; it wraps around at this width.
  unsigned generationBits = 32;
  /// Width of a stored generation (8, 16 or 32).
  unsigned generationStorageBits = 32;
  /// Bits of the row in a packed location or a Rows id; the archetype index
  /// is above.
  unsigned rowBits = 32;
  /// Width of a stored location (32 or 64).
  unsigned locationBits = 64;

  bool hasIds() const { return kind != Rows; }
  bool hasGenerations() const { return kind == Generational; }
};

/// A run of bytes of the arena that a saved world holds (see
/// WorldLayout::savedParts): all `bytes` of it, or, where `each` is not
/// zero, only its first rows: as many as the i64 at `countOffset` says,
/// of `each` bytes.
struct WorldPart {
  uint64_t offset;
  uint64_t bytes;
  uint64_t countOffset = 0;
  uint64_t each = 0;
};

/// Static layout of the whole world in one arena, computed from the
/// archetypes' components and capacities and from the resources.
///
/// The arena starts with one i64 entity count per archetype, in declaration
/// order. Resources follow, each starting on a cache line, with naturally
/// aligned fields. Columns follow, one per field, ordered by archetype,
/// then by the archetype's components, then by the component's fields; an
/// optional component's fields are followed by its presence column (one
/// i8 per entity, 1 if present). Each column starts at a 64-byte boundary,
/// pushed 17 cache lines beyond the end of the previous column: columns
/// laid out back to back from a page-aligned base would otherwise tend to
/// start at the same cache set, which costs a single core 7-8% on the
/// example (see bench/RESULTS.md). Each archetype's columns are followed by
/// its id column; an archetype that entities are despawned from or moved
/// out of also gets a pending counter in the header and pending lists after
/// its id column. An archetype's stamp columns (see StampPlan) come after
/// its component columns. The buffers of `ent.apply` follow the
/// archetypes, and the entity table comes last. Programs with reactive
/// queries keep a tick counter and each reactive query's last tick in the
/// header.
/// A stretch of the world's bytes as WorldLayout::compute placed them, one
/// after another (with what aligning it left before it).
struct WorldSpan {
  uint64_t from, to;
};

/// An array of the world, for a map of its memory (`ent map`): where it
/// starts; whose it is, by kind ("archetype", "unique", "relation",
/// "buffer", "index", "query", "log", "entities", "world") and name; what
/// of it (a component, "ids", "pending", ...) and which (a field).
struct WorldArray {
  uint64_t offset;
  std::string kind, owner, part, leaf;
};

struct WorldLayout {
  static constexpr uint64_t kArenaAlignment = 16384;
  static constexpr uint64_t kColumnAlignment = 64;
  static constexpr uint64_t kStagger = 17 * 64;

  SmallVector<WorldArchetype, 1> archetypes;
  SmallVector<WorldResource> resources;
  /// One entry per `ent.apply` and `ent.accumulate` in the module, in walk
  /// order; the lowering tags each op with its index (see kApplyIndexAttr).
  SmallVector<WorldApply> applies;
  static constexpr llvm::StringLiteral kApplyIndexAttr = "ent.apply_index";
  /// Relations in declaration order, and one entry per `ent.connect`
  /// inside a query, in walk order (tagged with kConnectIndexAttr).
  SmallVector<WorldRelation, 1> relations;
  SmallVector<WorldConnect> connects;
  static constexpr llvm::StringLiteral kConnectIndexAttr =
      "ent.connect_index";
  /// Buffers in declaration order, and one entry per `ent.append` inside
  /// a query, in walk order (tagged with kAppendIndexAttr).
  SmallVector<WorldBuffer, 1> buffers;
  SmallVector<WorldAppend> appends;
  static constexpr llvm::StringLiteral kAppendIndexAttr = "ent.append_index";
  /// The layout of `buffer`; it must be declared in the module.
  const WorldBuffer &getBuffer(StringAttr buffer) const;
  /// The number of entity keys relations index their edges by: the
  /// entity table's size, or for row ids `archetypes << rowBits`.
  int64_t entityKeys = 0;

  /// The layout of `relation`; it must be declared in the module.
  const WorldRelation &getRelation(StringAttr relation) const;
  /// Whether the reactive, cascading `query` goes only where its events
  /// lead, instead of through its whole tree: from the entities in its
  /// triggers' event logs, and from each one it changes, down to the
  /// children. That needs an order in which an entity's children come
  /// after it and can be found from it (a linked tree's list and links,
  /// or a sorted tree's rows), parents first, a log
  /// for every trigger, a ref up the tree (so that the entities without a
  /// parent are not visited), and for a trigger up the tree the parent
  /// itself to be the
  /// ancestor it means (the relation's targets all have the component).
  ///
  /// A linked tree is also followed from the leaves (children first),
  /// from an entity with an event to its parent, where a trigger is down
  /// the tree; and, parents first, to the sibling after or before, where
  /// a trigger is before or after it. That children or siblings have come
  /// or gone is in no log: then the whole tree is gone through.
  bool cascadeFollowsEvents(QueryOp query) const;
  /// Whether it does so over a tree without links, in a depth-first order
  /// worked out for it and kept with the tree: where the tree's rows do
  /// not serve (from the leaves, with a trigger on children or siblings,
  /// in an order asked for exactly), but its edges and what the sort
  /// noted of the siblings do.
  bool cascadeFollowsByWalk(QueryOp query) const;
  /// (The rules, for a tree gone through by its rows, or as one with
  /// links is.)
  bool cascadeFollows(QueryOp query, bool links) const;
  /// Whether a query that follows events also visits the entities
  /// without a parent (so one from the leaves, the others naming a
  /// parent), which a mark per row of their archetypes is kept for.
  bool cascadeFollowsToRoots(QueryOp query) const;

  /// Reactive queries: the stamps and where they are stored, the tick
  /// counter (an i64, 0 if there are no reactive queries), and per reactive
  /// query, in walk order, the tick at which it last started (an i64). The
  /// lowering tags each reactive query with its index (kReactiveIndexAttr).
  StampPlan stamps;
  uint64_t tickOffset = 0;
  SmallVector<uint64_t> reactiveOffsets;
  /// Bytes that are always zero: what is read for a component an
  /// archetype does not have, by a body that is the same code for those
  /// that have it. (Room for one value: a text of up to 1022 bytes.)
  static constexpr uint64_t kNothingBytes = 1024;
  uint64_t nothingOffset = 0;
  /// One log per stamp, in the order of `stamps.getStamps()`.
  SmallVector<WorldLog> logs;
  /// Per reactive query (by index) and trigger (in order): the header
  /// offset of the query's positions in the trigger's log (one i64 per
  /// segment), 0 if none.
  SmallVector<SmallVector<uint64_t>> readPositions;

  /// The log of `stamp`, or null if it has none.
  const WorldLog *findLog(const Stamp &stamp) const;
  static constexpr llvm::StringLiteral kReactiveIndexAttr =
      "ent.reactive_index";

  /// How entity ids are represented; see EntityScheme.
  EntityScheme entities;
  /// The entity table, indexed by an id's slot: the slot's generation and
  /// the packed location (archetype and row) of the entity living in it. A
  /// free slot's location holds the next free slot plus one (0 ends the
  /// list), so the free list needs no storage of its own. One entry per
  /// slot of total capacity. The next never-used slot and the head of the
  /// free list (plus one) are i64 counters in the header.
  int64_t entityCapacity = 0;
  uint64_t nextSlotOffset = 0;
  uint64_t freeHeadOffset = 0;
  uint64_t generationOffset = 0;
  uint64_t locationOffset = 0;
  /// Bytes taken by the counts at the start of the arena.
  uint64_t countsBytes = 0;
  /// Bytes taken by the counts and resources, which a new world zeroes.
  uint64_t headerBytes = 0;
  /// What else a new world zeroes, as (offset, bytes): the owners of a
  /// linked tree's slots, where zero says that a slot holds no edge. The
  /// memory a world is given need not be zero, and what it holds could be
  /// taken for the edges of entities that exist.
  SmallVector<std::pair<uint64_t, uint64_t>, 0> zeroed;
  /// What a new world sets to no entity (all ones, as `ent.nobody` is),
  /// as (offset, bytes): the uniques' entity fields, which start as
  /// `none`, not as the first entity.
  SmallVector<std::pair<uint64_t, uint64_t>, 0> nobodies;
  /// What a new world sets the uniques' fields to that are declared with a
  /// value (`volume: f32 = 1.0`), as (offset, bytes as they are stored).
  /// Written last: over the zeroes.
  SmallVector<std::pair<uint64_t, std::string>, 0> defaults;
  /// Total size of the arena.
  uint64_t totalBytes = 0;
  /// Where what a saved world holds ends: the uniques and buffers that
  /// are transient are all after it, so that they can be changed, added
  /// and taken away and a world saved before is still read.
  uint64_t savedBytes = 0;
  /// Each stretch placed, in order (the counts at the start of the world
  /// not among them).
  std::vector<WorldSpan> spans;
  /// The world's arrays, those that start at 0 left out, by offset.
  std::vector<WorldArray> arrays() const;

  /// What a declaration is marked with that is not part of a saved world
  /// (`transient unique`, `transient buffer`).
  static constexpr llvm::StringLiteral kTransientAttr = "ent.transient";
  /// On an ent.resource: what its fields start as, an attribute for each
  /// field as it is stored, a unit where none is declared.
  static constexpr llvm::StringLiteral kDefaultsAttr = "ent.defaults";
  /// On a buffer: it is a set (`set Name`), a bit for each entity key
  /// (see `entityKeys`) in its field `bits` of u64 words; its capacity
  /// the words, whatever it was declared with. Transient.
  static constexpr llvm::StringLiteral kSetAttr = "ent.set";
  /// Of a set: that it is a family of so many sets, one after another
  /// (an i64), each as many words as a set (see ent.set.add's `part`).
  static constexpr llvm::StringLiteral kSetPartsAttr = "ent.set_parts";
  /// On a component: the field its entities are placed by on many ranks
  /// (`distribute Colony by number`), a whole number (ranges of it) or an
  /// entity (with that one). Its archetypes are distributed.
  static constexpr llvm::StringLiteral kDistributeAttr = "ent.distribute";
  /// On the module: built for so many partitions (`--partitions`), each
  /// declared distributed archetype with rows of each partition's own.
  static constexpr llvm::StringLiteral kPartitionsAttr = "ent.partitions";
  /// On a buffer that an `!ent.index_of` reads: room for a power of two of
  /// rows, which such a row number is masked to.
  static constexpr llvm::StringLiteral kIndexedAttr = "ent.indexed";
  /// What of the arena a saved world holds, in the arena's order:
  /// everything, but the rows of columns and buffers beyond those in use,
  /// and what is declared transient. Where the world holds something a
  /// file cannot (a text of any length, which is an address), nothing,
  /// and `why` says what.
  SmallVector<WorldPart, 0> savedParts(std::string &why) const;
  /// A number that is another for another layout of what is saved: a
  /// file is read only by the program whose number it has.
  uint64_t savedFingerprint() const;

  /// Computes the layout, or emits an error on `module` and fails if a
  /// field has a type the world cannot store.
  static FailureOr<WorldLayout> compute(ModuleOp module);

  /// The layout of `resource`; it must be declared in the module.
  const WorldResource &getResource(StringAttr resource) const;
};

/// Bytes one element of `type` takes in world storage, or 0 if the type is
/// not supported (i1, i8, i16, i32, i64, index, f32, f64 and entity ids
/// are).
uint64_t getStorageBytes(Type type);

/// The bits a constant is stored as (a number's, a bool's), or none where
/// it is no number.
std::optional<llvm::APInt> storedBits(Attribute value);

} // namespace mlir::ent

#endif // ENT_WORLD_H
