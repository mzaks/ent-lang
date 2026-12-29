#include "Ent/World.h"
#include "Ent/Structure.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::ent;

std::optional<APInt> mlir::ent::storedBits(Attribute value) {
  if (auto number = dyn_cast<FloatAttr>(value))
    return number.getValue().bitcastToAPInt();
  if (auto number = dyn_cast<IntegerAttr>(value))
    return number.getValue();
  return std::nullopt;
}

uint64_t mlir::ent::getStorageBytes(Type type) {
  if (isa<IndexType, EntityType, StringType>(type))
    return 8;
  if (auto text = dyn_cast<TextType>(type))
    return text.getStorageBytes();
  if (auto named = dyn_cast<EnumType>(type))
    return named.getBits() / 8;
  if (auto index = dyn_cast<IndexOfType>(type))
    return index.getBits() / 8;
  if (auto integer = dyn_cast<IntegerType>(type)) {
    switch (integer.getWidth()) {
    case 1:
    case 8:
      return 1;
    case 16:
      return 2;
    case 32:
      return 4;
    case 64:
      return 8;
    default:
      return 0;
    }
  }
  if (type.isF32())
    return 4;
  if (type.isF64())
    return 8;
  return 0;
}

const WorldColumn *WorldArchetype::find(StringAttr component,
                                        StringAttr field) const {
  for (const WorldColumn &column : columns)
    if (!column.isStamp() && column.component == component &&
        column.field == field)
      return &column;
  return nullptr;
}

const WorldColumn *WorldArchetype::findStamp(const Stamp &stamp) const {
  for (const WorldColumn &column : columns)
    if (column.stamp && *column.stamp == stamp)
      return &column;
  return nullptr;
}

const WorldResourceField *WorldResource::find(StringAttr field) const {
  for (const WorldResourceField &entry : fields)
    if (entry.field == field)
      return &entry;
  return nullptr;
}

const WorldMove *WorldArchetype::findMove(StringAttr component,
                                          bool add) const {
  for (const WorldMove &move : moves)
    if (move.component == component && move.add == add)
      return &move;
  return nullptr;
}

const WorldApplyBuffer &WorldApply::find(unsigned archetype) const {
  for (const WorldApplyBuffer &buffer : buffers)
    if (buffer.archetype == archetype)
      return buffer;
  llvm_unreachable("the apply's query does not match the archetype");
}

const WorldColumn *WorldRelation::find(StringAttr field) const {
  for (const WorldColumn &column : fields)
    if (column.field == field)
      return &column;
  return nullptr;
}

const WorldColumn *WorldBuffer::find(StringRef field) const {
  for (const WorldColumn &column : fields)
    if (column.field.getValue() == field)
      return &column;
  return nullptr;
}

const WorldColumn *WorldBuffer::findBefore(StringRef field) const {
  for (const WorldColumn &column : before)
    if (column.field.getValue() == field)
      return &column;
  return nullptr;
}

const WorldAppend::Slots &WorldAppend::find(unsigned archetype) const {
  for (const Slots &entry : slots)
    if (entry.archetype == archetype)
      return entry;
  llvm_unreachable("no append slots for the archetype");
}

const WorldBuffer &WorldLayout::getBuffer(StringAttr buffer) const {
  for (const WorldBuffer &entry : buffers)
    if (BufferOp(entry.op).getSymNameAttr() == buffer)
      return entry;
  llvm_unreachable("unknown buffer");
}

const WorldConnect::Buffer &WorldConnect::find(unsigned archetype) const {
  for (const Buffer &buffer : buffers)
    if (buffer.archetype == archetype)
      return buffer;
  llvm_unreachable("the connect's query does not match the archetype");
}

bool WorldLayout::cascadeFollows(QueryOp query, bool links) const {
  SmallVector<Trigger> triggers = getTriggers(query);
  if (!query.getCascade() || triggers.empty())
    return false;
  FlatSymbolRefAttr cascade = query.getCascade();
  const WorldRelation &tree = getRelation(cascade.getAttr());
  bool leavesFirst = query.isLeavesFirst();
  // (An order that is asked for exactly is followed in where the tree
  // has links to find the children by: the order says where each is.)
  StringRef traversal = query.getTraversal();
  if (!traversal.empty() && !links)
    return false;
  // (A tree in several archetypes whose children are in an order is gone
  // through by its list, not depth by depth.)
  if (!links && tree.sortedArchetypes.size() > 1 && tree.isOrdered())
    return false;
  if (!(tree.linked || !tree.sortedArchetypes.empty()))
    return false;
  // (Only a tree with links is followed from the leaves, to the parents.)
  if (leavesFirst && !links)
    return false;
  auto refs = [&](function_ref<bool(RefType)> test) {
    return llvm::any_of(query.getBody().getArgumentTypes(), [&](Type type) {
      auto ref = dyn_cast<RefType>(type);
      return ref && test(ref);
    });
  };
  // (By its rows, a tree is followed from parent to child: not to the
  // entities without a parent, which a query that names no parent
  // visits too.)
  if (!links && !leavesFirst && !refs([&](RefType ref) {
        return ref.getVia() == cascade && !ref.getIsBefore() &&
               !ref.getIsAfter() && !ref.getIsOptional();
      }))
    return false;
  // (More than one step up is asked of each entity as it is come to, not
  // passed down: which a linked tree's list does for every ref.)
  if (!links &&
      refs([](RefType ref) { return ref.getHops() != 1 || ref.hasPath(); }))
    return false;
  for (const Trigger &trigger : triggers) {
    if (!findLog(getStamp(trigger)))
      return false;
    switch (trigger.where) {
    case Trigger::Own:
      break;
    case Trigger::Up:
      // The parent itself must be the ancestor the trigger means: the
      // relation's targets all have the component, or the refs to it are
      // to the parent and no further.
      // (From the leaves a parent comes after its children; one along
      // another tree is like anything else that changed.)
      if (leavesFirst && trigger.via == cascade)
        return false;
      // By its rows a tree is followed from parent to child, where the
      // parent itself is the ancestor the trigger means: the tree's
      // targets all have the component. Else back along the steps of the
      // way, to the children along each tree, or, for a step to the
      // nearest ancestor that has some components, down a tree with
      // links for as long as those are not there.
      if (!links) {
        if (trigger.path || trigger.hops != 1 ||
            tree.getTrusted(/*target=*/true) != trigger.component)
          return false;
        break;
      }
      // (Down a tree without links there is room for one such step. And
      // who got another sibling is known of the tree the query goes
      // along.)
      {
        unsigned without = 0;
        for (const TriggerStep &step : getSteps(trigger, query)) {
          without += step.nearest && !getRelation(step.tree.getAttr()).linked;
          if (step.sibling && step.tree != cascade)
            return false;
        }
        if (without > 1)
          return false;
      }
      break;
    case Trigger::Down:
      if (!links)
        return false;
      break;
    case Trigger::Before:
    case Trigger::After:
      if (leavesFirst || !links)
        return false;
      break;
    }
  }
  return true;
}

bool WorldLayout::cascadeFollowsEvents(QueryOp query) const {
  if (!query.getCascade())
    return false;
  if (getRelation(query.getCascade().getAttr()).linked)
    return cascadeFollows(query, /*links=*/true);
  return cascadeFollows(query, /*links=*/false) ||
         cascadeFollows(query, /*links=*/true);
}

bool WorldLayout::cascadeFollowsByWalk(QueryOp query) const {
  return query.getCascade() &&
         !getRelation(query.getCascade().getAttr()).linked &&
         !cascadeFollows(query, /*links=*/false) &&
         cascadeFollows(query, /*links=*/true);
}

bool WorldLayout::cascadeFollowsToRoots(QueryOp query) const {
  if (!cascadeFollowsEvents(query))
    return false;
  FlatSymbolRefAttr cascade = query.getCascade();
  return llvm::none_of(query.getBody().getArgumentTypes(), [&](Type type) {
    auto ref = dyn_cast<RefType>(type);
    return ref && ref.getVia() == cascade && !ref.getIsOptional();
  });
}

const WorldRelation &WorldLayout::getRelation(StringAttr relation) const {
  for (const WorldRelation &entry : relations)
    if (RelationOp(entry.op).getSymNameAttr() == relation)
      return entry;
  llvm_unreachable("relation is not part of the layout");
}

const WorldLog *WorldLayout::findLog(const Stamp &stamp) const {
  ArrayRef<Stamp> all = stamps.getStamps();
  auto *it = llvm::find(all, stamp);
  if (it == all.end() || !logs[it - all.begin()].exists())
    return nullptr;
  return &logs[it - all.begin()];
}

const WorldResource &WorldLayout::getResource(StringAttr resource) const {
  for (const WorldResource &entry : resources)
    if (ResourceOp(entry.op).getSymNameAttr() == resource)
      return entry;
  llvm_unreachable("resource is not part of the layout");
}

FailureOr<WorldLayout> WorldLayout::compute(ModuleOp module) {
  SymbolTable symbols(module);
  WorldLayout layout;
  for (ArchetypeOp archetype : module.getOps<ArchetypeOp>()) {
    WorldArchetype entry;
    entry.op = archetype;
    entry.capacity = archetype.getCapacity();
    entry.index = layout.archetypes.size();
    // (On many ranks: by the component it has that is distributed. Two
    // would place it two ways.)
    for (Attribute held : archetype.getComponents()) {
      auto name = cast<FlatSymbolRefAttr>(held);
      auto component = symbols.lookup<ComponentOp>(name.getValue());
      auto field = component ? component->getAttrOfType<StringAttr>(
                                   WorldLayout::kDistributeAttr)
                             : StringAttr();
      if (!field)
        continue;
      if (entry.distributeField)
        return archetype.emitError("holds two distributed components, ")
               << entry.distributeComponent << " and " << name
               << ": its entities would be placed two ways";
      entry.distributeComponent = name.getAttr();
      entry.distributeField = field;
    }
    // (Built for partitions: each partition rows of its own, twice an even
    // share of the capacity, which costs nothing where it is not used.)
    if (auto partitions =
            module->getAttrOfType<IntegerAttr>(WorldLayout::kPartitionsAttr);
        partitions && partitions.getInt() > 0 && entry.distributeField) {
      int64_t n = partitions.getInt();
      entry.partitionRows = std::max<int64_t>(1, (2 * entry.capacity + n - 1) / n);
      entry.capacity = n * entry.partitionRows;
    }
    layout.archetypes.push_back(std::move(entry));
  }
  layout.countsBytes = 8 * layout.archetypes.size();

  // (Each stretch placed kept, for a map of the world's memory: where
  // `end` moves past the furthest it has been.)
  struct Cursor {
    uint64_t at, most;
    std::vector<WorldSpan> &spans;
    operator uint64_t() const { return at; }
    Cursor &operator=(uint64_t to) {
      if (to > most) {
        spans.push_back({most, to});
        most = to;
      }
      at = to;
      return *this;
    }
    Cursor &operator+=(uint64_t bytes) { return *this = at + bytes; }
  };
  Cursor end{layout.countsBytes, layout.countsBytes, layout.spans};
  // Archetypes that some query despawns from or moves entities out of need
  // pending lists and a counter for the rows to remove when that query
  // ends; moves also need to know their target and, for an add, the values.
  llvm::SmallPtrSet<Operation *, 4> despawned;
  module.walk([&](DespawnOp despawn) {
    for (ArchetypeOp archetype :
         getMatchedArchetypes(despawn->getParentOfType<QueryOp>()))
      despawned.insert(archetype);
  });
  auto recordMoves = [&](Operation *op, FlatSymbolRefAttr component,
                         bool add) {
    for (ArchetypeOp source :
         getMatchedArchetypes(op->getParentOfType<QueryOp>())) {
      ComponentChange change = classifyChange(source, component, add);
      if (change.kind != ComponentChange::Move)
        continue;
      for (WorldArchetype &archetype : layout.archetypes)
        if (archetype.op == source &&
            !archetype.findMove(component.getAttr(), add))
          archetype.moves.push_back({change.target, component.getAttr(), add,
                                     unsigned(archetype.moves.size() + 1),
                                     {}});
    }
  };
  module.walk([&](AddOp add) {
    recordMoves(add, add.getComponentAttr(), /*add=*/true);
  });
  module.walk([&](RemoveOp remove) {
    recordMoves(remove, remove.getComponentAttr(), /*add=*/false);
  });
  // Choose how ids are represented, before the columns: relation fields
  // are stored at the id's width.
  EntityScheme &scheme = layout.entities;
  int64_t maxCapacity = 1;
  for (const WorldArchetype &archetype : layout.archetypes) {
    maxCapacity = std::max(maxCapacity, archetype.capacity);
    layout.entityCapacity += archetype.capacity;
  }
  scheme.rowBits = std::max(1u, llvm::Log2_64_Ceil(maxCapacity));
  unsigned archetypeBits =
      std::max(1u, llvm::Log2_64_Ceil(layout.archetypes.size()));
  scheme.locationBits = scheme.rowBits + archetypeBits <= 32 ? 32 : 64;
  // An archetype sorted by a tree moves its rows too.
  for (RelationOp relation : module.getOps<RelationOp>()) {
    if (!relation.getSorted())
      continue;
    FailureOr<SmallVector<ArchetypeOp>> sorted =
        getSortedArchetypes(relation);
    if (failed(sorted))
      return failure();
    for (WorldArchetype &archetype : layout.archetypes)
      if (llvm::is_contained(*sorted, ArchetypeOp(archetype.op)))
        archetype.sortedBy = relation.getSymNameAttr();
  }
  // And one a clustered index keeps in its order: the one archetype that
  // holds the index's entities, not one a sorted tree keeps.
  for (BufferOp buffer : module.getOps<BufferOp>()) {
    auto info = buffer->getAttrOfType<DictionaryAttr>("ent.index");
    if (!info || !info.get("clustered"))
      continue;
    auto of = cast<ArrayAttr>(info.get("of"));
    SmallVector<WorldArchetype *> holders;
    for (WorldArchetype &archetype : layout.archetypes)
      if (llvm::all_of(of, [&](Attribute component) {
            auto name = FlatSymbolRefAttr::get(cast<StringAttr>(component));
            return ArchetypeOp(archetype.op).contains(name) &&
                   !ArchetypeOp(archetype.op).isOptional(name);
          }))
        holders.push_back(&archetype);
    if (holders.size() != 1)
      return buffer.emitError("the clustered index '")
             << buffer.getSymName()
             << "' keeps its entities' rows in its order, so they are of "
                "one archetype; they are of "
             << holders.size();
    if (holders[0]->isSorted())
      return buffer.emitError("the clustered index '")
             << buffer.getSymName() << "' would keep the rows of @"
             << ArchetypeOp(holders[0]->op).getSymName()
             << " in its order, which @" << holders[0]->sortedBy.getValue()
             << " (a sorted tree) keeps in its own";
    if (holders[0]->isClustered())
      return buffer.emitError("@") << ArchetypeOp(holders[0]->op).getSymName()
                                   << " has one clustered index already: @"
                                   << holders[0]->clusteredBy.getValue();
    holders[0]->clusteredBy = buffer.getSymNameAttr();
  }
  bool moves = llvm::any_of(layout.archetypes, [](const WorldArchetype &a) {
    return !a.moves.empty() || a.isSorted() || a.isClustered();
  });
  auto attr = [&](StringRef name, int64_t otherwise) {
    if (auto value = module->getAttrOfType<IntegerAttr>(name))
      return value.getInt();
    return otherwise;
  };
  bool wide = attr("ent.entity_id_bits", 0) == 64;
  unsigned minGenerationBits = attr("ent.min_generation_bits", 8);
  scheme.slotBits = std::max(1u, llvm::Log2_64_Ceil(layout.entityCapacity));
  if (despawned.empty() && !moves) {
    scheme.kind = EntityScheme::Rows;
    scheme.idBits = !wide && scheme.locationBits == 32 ? 32 : 64;
    scheme.generationBits = scheme.generationStorageBits = 0;
  } else if (despawned.empty()) {
    scheme.kind = EntityScheme::Slots;
    scheme.idBits = !wide && scheme.slotBits <= 32 ? 32 : 64;
    scheme.generationBits = scheme.generationStorageBits = 0;
  } else {
    scheme.kind = EntityScheme::Generational;
    if (!wide && scheme.slotBits + minGenerationBits <= 32) {
      scheme.idBits = 32;
      scheme.generationBits = 32 - scheme.slotBits;
    } else {
      scheme.idBits = 64;
      scheme.generationBits = std::min(32u, 64 - scheme.slotBits);
    }
    scheme.generationStorageBits = scheme.generationBits <= 8    ? 8
                                   : scheme.generationBits <= 16 ? 16
                                                                 : 32;
  }

  layout.entityKeys =
      scheme.kind == EntityScheme::Rows
          ? int64_t(layout.archetypes.size()) << scheme.rowBits
          : layout.entityCapacity;

  // Bytes a field of `type` takes; ids take the scheme's width.
  auto storageBytes = [&](Type type) -> uint64_t {
    if (isa<EntityType>(type))
      return scheme.idBits / 8;
    return getStorageBytes(type);
  };

  // What is transient is put after all that a saved world holds (see
  // `savedBytes`), so that it can change and a file saved before is still
  // read: the uniques and buffers marked so are passed over here and
  // placed last.
  auto transient = [](Operation *op) { return op->hasAttr(kTransientAttr); };
  auto placeResource = [&](WorldResource &entry) -> LogicalResult {
    ResourceOp resource(entry.op);
    end = llvm::alignTo(end, kColumnAlignment);
    auto defaults = resource->getAttrOfType<ArrayAttr>(kDefaultsAttr);
    for (auto [index, name, typeAttr] : llvm::enumerate(
             resource.getFieldNames(), resource.getFieldTypes())) {
      Type type = cast<TypeAttr>(typeAttr).getValue();
      uint64_t bytes = storageBytes(type);
      if (bytes == 0)
        return resource.emitOpError("field ")
               << name << " has type " << type
               << ", which world storage does not support";
      uint64_t offset = llvm::alignTo(end, bytes);
      entry.fields.push_back({cast<StringAttr>(name), type, offset});
      if (isa<EntityType>(type))
        layout.nobodies.push_back({offset, bytes});
      if (defaults && !isa<UnitAttr>(defaults[index])) {
        // (Lowest byte first, as every machine the compiler is for.)
        APInt bits = storedBits(defaults[index])->zext(8 * bytes);
        std::string stored(bytes, 0);
        for (uint64_t i = 0; i < bytes; ++i)
          stored[i] = char(bits.extractBitsAsZExtValue(8, 8 * i));
        // (Nought is what it is without.)
        if (!bits.isZero())
          layout.defaults.push_back({offset, std::move(stored)});
      }
      end = offset + bytes;
    }
    return success();
  };
  for (ResourceOp resource : module.getOps<ResourceOp>()) {
    WorldResource entry;
    entry.op = resource;
    if (!transient(resource) && failed(placeResource(entry)))
      return failure();
    layout.resources.push_back(std::move(entry));
  }
  auto needsPending = [&](const WorldArchetype &archetype) {
    return despawned.contains(archetype.op) || !archetype.moves.empty();
  };
  for (WorldArchetype &archetype : layout.archetypes)
    if (needsPending(archetype)) {
      end = llvm::alignTo(end, 8);
      archetype.pendingCountOffset = end;
      end += 8;
    }
  for (WorldArchetype &archetype : layout.archetypes)
    if (archetype.isSorted()) {
      end = llvm::alignTo(end, 8);
      archetype.rootCountOffset = end;
      end += 8;
    }
  // Relations: their edge counts and clean flags.
  for (RelationOp relation : module.getOps<RelationOp>()) {
    WorldRelation entry;
    entry.op = relation;
    entry.capacity = relation.getCapacity();
    end = llvm::alignTo(end, 8);
    entry.countOffset = end;
    entry.cleanOffset = end + 8;
    end += 16;
    entry.tree = relation.getTree();
    if (relation.isOrdered()) {
      entry.orderComponent = relation.getOrderComponentAttr().getAttr();
      entry.orderField = relation.getOrderFieldAttr();
    }
    entry.linked = relation.getTree() && !relation.getSorted();
    for (bool target : {false, true})
      entry.trusted[target] = getTrustedEndpoint(relation, target);
    for (const WorldArchetype &archetype : layout.archetypes)
      if (archetype.sortedBy == relation.getSymNameAttr())
        entry.sortedArchetypes.push_back(archetype.index);
    if (!entry.sortedArchetypes.empty()) {
      entry.depthOffset = end;
      end += 8;
    }
    if (entry.tree) {
      entry.orderCountOffset = end;
      end += 8;
    }
    if (entry.tree && !entry.linked) {
      entry.sortedCountOffset = end;
      end += 8;
    }
    if (entry.linked && scheme.hasIds()) {
      entry.staleOffset = end;
      end += 8;
    }
    layout.relations.push_back(std::move(entry));
  }
  // Buffers: how many rows each has.
  for (BufferOp buffer : module.getOps<BufferOp>()) {
    WorldBuffer entry;
    entry.op = buffer;
    // A set: a bit for each entity key, so many words. (Keys are slots or
    // row ids, which a destroyed entity's slot would be given again: not
    // yet in a program that destroys entities. On many ranks each keeps
    // all of it.)
    // (A family of sets is an index's, which is made anew where entities
    // were destroyed or made: a slot given again is in none then.)
    auto parts = buffer->getAttrOfType<IntegerAttr>(kSetPartsAttr);
    if (buffer->hasAttr(kSetAttr)) {
      if (scheme.kind == EntityScheme::Generational && !parts)
        return buffer.emitError("a set in a program that destroys "
                                "entities: not yet");
      entry.set = true;
      entry.parts = parts ? parts.getInt() : 1;
      buffer.setCapacity(entry.parts *
                         std::max<int64_t>(1, (layout.entityKeys + 63) / 64));
    }
    entry.capacity = buffer.getCapacity();
    entry.rows = buffer->hasAttr(kIndexedAttr)
                     ? int64_t(llvm::PowerOf2Ceil(entry.capacity))
                     : entry.capacity;
    if (!transient(buffer)) {
      end = llvm::alignTo(end, 8);
      entry.countOffset = end;
      end += 8;
    }
    layout.buffers.push_back(std::move(entry));
  }
  end = llvm::alignTo(end, 8);
  layout.nextSlotOffset = end;
  layout.freeHeadOffset = end + 8;
  end += 16;
  // Reactive queries: the tick counter and each query's last tick.
  layout.stamps = StampPlan::compute(module);
  module.walk([&](QueryOp query) {
    if (getTriggers(query).empty())
      return;
    if (!layout.tickOffset) {
      layout.tickOffset = end;
      end += 8;
    }
    layout.reactiveOffsets.push_back(end);
    end += 8;
  });
  // Event logs: a capacity per stamp, the largest any trigger asks for
  // (`log N`), or by default an eighth of the entities of the largest
  // archetype that can carry the stamp (not of all of them: an entity is
  // in one at a time, and a kind of entity in several archetypes, by its
  // tags apart, would have a log as long as all their rooms); rounded up
  // to a power of two so positions wrap with a mask.
  ArrayRef<Stamp> stamps = layout.stamps.getStamps();
  SmallVector<std::optional<int64_t>> asked(stamps.size());
  module.walk([&](QueryOp query) {
    for (const Trigger &trigger : getTriggers(query)) {
      if (!trigger.logCapacity)
        continue;
      auto &entry = asked[llvm::find(stamps, getStamp(trigger)) -
                          stamps.begin()];
      entry = std::max(entry.value_or(0), *trigger.logCapacity);
    }
  });
  for (auto [stamp, request] : llvm::zip(stamps, asked)) {
    WorldLog log;
    int64_t entities = 0;
    for (const WorldArchetype &archetype : layout.archetypes)
      if (layout.stamps.stores(archetype.op, stamp))
        entities = std::max(entities, archetype.capacity);
    // (Connects: of as many entities as the relation has edges.)
    if (stamp.kind == Trigger::Connected)
      entities = layout.getRelation(stamp.component).capacity;
    // (By default an eighth of the entities, and no more than a million
    // events between two runs of its readers: a log's rings reuse their
    // pages only when they come round, so one made for many more entities
    // than a run sees would keep a page for every event since the start.
    // Where more come, the readers go through all, as where one is lost.)
    int64_t capacity =
        request ? *request
                : std::clamp<int64_t>(entities / 8, 64, int64_t(1) << 20);
    if (capacity > 0) {
      log.capacity = int64_t(llvm::PowerOf2Ceil(uint64_t(capacity)));
      log.segments = std::clamp<int64_t>(
          log.capacity / WorldLog::kMinSegmentCapacity, 1,
          WorldLog::kMaxSegments);
      log.segmentCapacity = log.capacity / log.segments;
      end = llvm::alignTo(end, WorldLog::kSegmentStride);
      log.countsOffset = end;
      end += log.segments * WorldLog::kSegmentStride;
      log.endsOffset = end;
      end += 8 * log.segments;
    }
    layout.logs.push_back(std::move(log));
  }
  module.walk([&](QueryOp query) {
    SmallVector<Trigger> triggers = getTriggers(query);
    if (triggers.empty())
      return;
    SmallVector<uint64_t> positions;
    for (const Trigger &trigger : triggers) {
      WorldLog &log =
          layout.logs[llvm::find(stamps, getStamp(trigger)) - stamps.begin()];
      // (A cascading query that goes through its whole tree reads no
      // log.)
      bool scans = query.getCascade() && !layout.cascadeFollowsEvents(query);
      // (Nor does one that matches no archetype, and never runs: a
      // reader that never reads would make every log it has look full to
      // the others.)
      scans |= query.getCascade() &&
               llvm::none_of(layout.archetypes,
                             [&](const WorldArchetype &archetype) {
                               return matches(query, archetype.op);
                             });
      if (!log.exists() || scans) {
        positions.push_back(0);
        continue;
      }
      log.readerOffsets.push_back(end);
      positions.push_back(end);
      end += 8 * log.segments;
    }
    layout.readPositions.push_back(std::move(positions));
  });
  layout.headerBytes = end;

  for (WorldArchetype &archetype : layout.archetypes) {
    for (Attribute attr : archetype.op.getComponents()) {
      auto componentName = cast<FlatSymbolRefAttr>(attr).getAttr();
      auto component = symbols.lookup<ComponentOp>(componentName);
      for (auto [name, typeAttr] :
           llvm::zip(component.getFieldNames(), component.getFieldTypes())) {
        Type type = cast<TypeAttr>(typeAttr).getValue();
        uint64_t bytes = storageBytes(type);
        if (bytes == 0)
          return component.emitOpError("field ")
                 << name << " has type " << type
                 << ", which world storage does not support";
        uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
        archetype.columns.push_back(
            {componentName, cast<StringAttr>(name), type, offset});
        end = offset + bytes * archetype.capacity;
      }
      // An optional component also gets a presence byte per entity, as a
      // column with an empty field name.
      if (archetype.op.isOptional(cast<FlatSymbolRefAttr>(attr))) {
        uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
        archetype.columns.push_back(
            {componentName, StringAttr::get(module.getContext(), ""),
             IntegerType::get(module.getContext(), 8), offset});
        end = offset + archetype.capacity;
      }
    }
    auto place = [&](uint64_t bytes) {
      uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
      end = offset + bytes * archetype.capacity;
      return offset;
    };
    for (const Stamp &stamp : layout.stamps.getStamps())
      if (layout.stamps.stores(archetype.op, stamp))
        archetype.columns.push_back(
            {stamp.component, StringAttr::get(module.getContext(), ""),
             IntegerType::get(module.getContext(), 64), place(8), stamp});
    if (scheme.hasIds())
      archetype.idOffset = place(scheme.idBits / 8);
    if (needsPending(archetype))
      archetype.pendingOffset = place(4);
    if (archetype.isSorted()) {
      // Alone in its tree, or one of several archetypes.
      int64_t others = 0, sources = 0;
      for (const WorldArchetype &other : layout.archetypes)
        if (other.sortedBy == archetype.sortedBy) {
          ++others;
          sources += other.capacity;
        }
      if (llvm::is_contained(
              layout.stamps.getStamps(),
              Stamp{Trigger::Connected, archetype.sortedBy,
                    StringAttr::get(module.getContext(), "")}))
        archetype.connectedRowOffset = place(8);
      if (others == 1) {
        archetype.parentRowOffset = place(4);
        archetype.childBeginOffset = place(4);
        archetype.childEndOffset = place(4);
      } else {
        archetype.parentLocationOffset = place(scheme.locationBits / 8);
        if (layout.getRelation(archetype.sortedBy).isOrdered())
          archetype.beforeIdOffset = place(scheme.idBits / 8),
          archetype.afterIdOffset = place(scheme.idBits / 8);
        bool followed = false;
        module.walk([&](QueryOp query) {
          followed |= query.getCascade() &&
                      query.getCascade().getAttr() == archetype.sortedBy &&
                      layout.cascadeFollowsEvents(query);
        });
        // (A query that adds into ancestors wants every row's children
        // too, to keep those of one parent with one thread.)
        bool sends = false;
        module.walk([&](QueryOp query) {
          if (query.getCascade() &&
              query.getCascade().getAttr() == archetype.sortedBy)
            query.getBody().walk([&](CombineOp) { sends = true; });
        });
        if (followed || sends)
          for (int64_t other = 0; other < others; ++other) {
            uint64_t begin = place(4);
            archetype.childRangeOffsets.push_back({begin, place(4)});
          }
        if (followed) {
          archetype.marksOffset = llvm::alignTo(end, kColumnAlignment);
          end = archetype.marksOffset + 8 * archetype.markWords();
          layout.zeroed.push_back(
              {archetype.marksOffset, uint64_t(8 * archetype.markWords())});
        }
      }
      // A depth for every entity that can have a parent, and two more.
      archetype.levelCapacity = sources + 2;
      uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
      archetype.levelStartOffset = offset;
      end = offset + 4 * archetype.levelCapacity;
      archetype.newRowOffset = place(4);
      for (const WorldColumn &column : archetype.columns)
        archetype.columnScratchOffsets.push_back(
            place(storageBytes(column.type)));
      archetype.idScratchOffset = place(scheme.idBits / 8);
    }
    // (Of a clustered one, the same places for its rows to move through.)
    if (archetype.isClustered()) {
      archetype.newRowOffset = place(4);
      for (const WorldColumn &column : archetype.columns)
        archetype.columnScratchOffsets.push_back(
            place(storageBytes(column.type)));
      archetype.idScratchOffset = place(scheme.idBits / 8);
    }
    if (!archetype.moves.empty()) {
      archetype.pendingActionOffset = place(4);
      for (WorldMove &move : archetype.moves) {
        if (!move.add)
          continue;
        auto component = SymbolTable::lookupNearestSymbolFrom<ComponentOp>(
            module, FlatSymbolRefAttr::get(move.component));
        for (auto [name, typeAttr] : llvm::zip(component.getFieldNames(),
                                               component.getFieldTypes())) {
          Type type = cast<TypeAttr>(typeAttr).getValue();
          move.values.push_back({move.component, cast<StringAttr>(name), type,
                                 place(storageBytes(type))});
        }
      }
    }
  }

  // A target id and a value per row, for each apply and each archetype its
  // query matches.
  // Accumulates into resources use the same buffers, the id saying only
  // whether the row sent a value.
  // (Room a `for` works in and leaves as it found it, as the rows appended
  // and the edges connected inside queries below: placed after what a
  // saved world holds, so a file is not the larger for it and is read by
  // another program of the same state whatever its loops send.)
  auto placeSends = [&] {
  module.walk([&](Operation *apply) {
    if (!isa<ApplyOp, AccumulateOp>(apply))
      return;
    WorldApply entry;
    entry.type = apply->getOperand(apply->getNumOperands() - 1).getType();
    // (One in a function that was given the component lands where it
    // stands: no buffer, but its place in the list.)
    auto sender = apply->getParentOfType<QueryOp>();
    for (ArchetypeOp source :
         sender ? getMatchedArchetypes(sender) : SmallVector<ArchetypeOp>()) {
      for (WorldArchetype &archetype : layout.archetypes) {
        if (archetype.op != source)
          continue;
        auto place = [&](uint64_t bytes) {
          uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
          end = offset + bytes * archetype.capacity;
          return offset;
        };
        uint64_t ids = place(scheme.idBits / 8);
        entry.buffers.push_back(
            {archetype.index, ids, place(storageBytes(entry.type))});
      }
    }
    if (auto edges = apply->getParentOfType<EdgesOp>()) {
      // A slot per edge: of the table, or of a linked tree's keys.
      auto relation =
          symbols.lookup<RelationOp>(edges.getRelationAttr().getAttr());
      entry.edgeCapacity = relation.getTree() && !relation.getSorted()
                               ? layout.entityKeys
                               : relation.getCapacity();
      auto place = [&](uint64_t bytes) {
        uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
        end = offset + bytes * entry.edgeCapacity;
        return offset;
      };
      entry.edgeIdOffset = place(scheme.idBits / 8);
      entry.edgeValueOffset = place(storageBytes(entry.type));
    }
    layout.applies.push_back(std::move(entry));
  });
  };

  // Relations: the edge table, the offsets, and the scratch for sorting.
  // The number of each entity's connect, for a tree with an order.
  for (WorldRelation &relation : layout.relations)
    if (relation.isOrdered()) {
      relation.sequenceOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.sequenceOffset + 8 * (layout.entityKeys + 1);
      layout.zeroed.push_back(
          {relation.sequenceOffset, uint64_t(8 * (layout.entityKeys + 1))});
      relation.orderKeysOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.orderKeysOffset + 8 * layout.entityKeys;
    }
  // When each entity was connected, for a tree some trigger is up.
  for (WorldRelation &relation : layout.relations)
    if (llvm::is_contained(
            layout.stamps.getStamps(),
            Stamp{Trigger::Connected, RelationOp(relation.op).getSymNameAttr(),
                  StringAttr::get(module.getContext(), "")})) {
      relation.connectedOffset = llvm::alignTo(end, kColumnAlignment);
      // (And one more: the tick of the latest connect of any entity.)
      end = relation.connectedOffset + 8 * (layout.entityKeys + 1);
      layout.zeroed.push_back(
          {relation.connectedOffset, uint64_t(8 * (layout.entityKeys + 1))});
    }
  // Room to work an order out in, for a tree some query asks one of.
  for (WorldRelation &relation : layout.relations) {
    bool asked = false;
    module.walk([&](QueryOp query) {
      asked |= query.getCascade() &&
               query.getCascade().getAttr() ==
                   RelationOp(relation.op).getSymNameAttr() &&
               (relation.walksInOrder(query.getTraversal()) ||
                layout.cascadeFollowsByWalk(query));
    });
    if (!asked)
      continue;
    uint64_t idBytes = scheme.idBits / 8;
    relation.walkOrderOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.walkOrderOffset + idBytes * relation.walkCapacity();
    relation.walkParentsOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.walkParentsOffset + idBytes * relation.walkCapacity();
    relation.walkSizesOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.walkSizesOffset + 8 * (layout.entityKeys + 1);
    relation.walkCursorsOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.walkCursorsOffset + 8 * (layout.entityKeys + 1);
    relation.walkStateOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.walkStateOffset + 16;
    layout.zeroed.push_back({relation.walkStateOffset, 16});
    relation.walkPlacesOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.walkPlacesOffset + 8 * layout.entityKeys;
  }
  for (WorldRelation &relation : layout.relations) {
    bool asked = false;
    module.walk([&](QueryOp query) {
      for (const Trigger &trigger : getTriggers(query))
        for (const TriggerStep &step : getSteps(trigger, query))
          asked |= step.nearest &&
                   step.tree.getAttr() ==
                       RelationOp(relation.op).getSymNameAttr();
    });
    if (asked && !relation.linked) {
      relation.reachStackOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.reachStackOffset + 8 * layout.entityKeys;
    }
  }
  // When each entity's children last changed, for a tree some trigger is
  // down.
  for (WorldRelation &relation : layout.relations) {
    bool asked = false, siblings = false;
    module.walk([&](QueryOp query) {
      for (const Trigger &trigger : getTriggers(query)) {
        if (!trigger.via ||
            trigger.via.getAttr() != RelationOp(relation.op).getSymNameAttr())
          continue;
        asked |= trigger.where == Trigger::Down;
        siblings |= trigger.where == Trigger::Before ||
                    trigger.where == Trigger::After;
      }
      // (A way that goes on to a sibling of an entity it has come to
      // wants the siblings known by the entities' keys, where the tree
      // has no links, and what changes them noted, where a trigger asks.)
      for (Type type : query.getBody().getArgumentTypes()) {
        auto ref = dyn_cast<RefType>(type);
        if (!ref || !ref.hasPath())
          continue;
        for (Attribute attr : ref.getPath()) {
          auto step = cast<ArrayAttr>(attr);
          StringRef kind = cast<StringAttr>(step[0]).getValue();
          siblings |= (kind == "before" || kind == "after") &&
                      cast<FlatSymbolRefAttr>(step[1]).getAttr() ==
                          RelationOp(relation.op).getSymNameAttr();
        }
      }
    });
    if (asked) {
      relation.childTicksOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.childTicksOffset + 8 * layout.entityKeys;
      layout.zeroed.push_back(
          {relation.childTicksOffset, uint64_t(8 * layout.entityKeys)});
    }
    if (!relation.linked) {
      uint64_t idBytes = scheme.idBits / 8;
      if (asked) {
        relation.childCountsOffset = llvm::alignTo(end, kColumnAlignment);
        end = relation.childCountsOffset + 8 * layout.entityKeys;
        layout.zeroed.push_back(
            {relation.childCountsOffset, uint64_t(8 * layout.entityKeys)});
      }
      if (siblings) {
        relation.siblingIdsBeforeOffset =
            llvm::alignTo(end, kColumnAlignment);
        end = relation.siblingIdsBeforeOffset + idBytes * layout.entityKeys;
        relation.siblingIdsAfterOffset = llvm::alignTo(end, kColumnAlignment);
        end = relation.siblingIdsAfterOffset + idBytes * layout.entityKeys;
        layout.zeroed.push_back(
            {relation.siblingIdsBeforeOffset,
             end - relation.siblingIdsBeforeOffset});
      }
    }
    // (And the ring of the entities these last happened to.)
    if (asked || siblings) {
      relation.touchedOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.touchedOffset +
            scheme.idBits / 8 * WorldRelation::kTouched;
      relation.touchedTicksOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.touchedTicksOffset + 8 * WorldRelation::kTouched;
      relation.touchedStateOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.touchedStateOffset + 16;
      layout.zeroed.push_back({relation.touchedOffset,
                               end - relation.touchedOffset});
    }
    if (siblings) {
      relation.siblingTicksOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.siblingTicksOffset + 8 * layout.entityKeys;
      layout.zeroed.push_back(
          {relation.siblingTicksOffset, uint64_t(8 * layout.entityKeys)});
      relation.siblingsBeforeOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.siblingsBeforeOffset +
            relation.offsetBits / 8 * layout.entityKeys;
      relation.siblingsAfterOffset = llvm::alignTo(end, kColumnAlignment);
      end = relation.siblingsAfterOffset +
            relation.offsetBits / 8 * layout.entityKeys;
    }
  }
  // A mark per row, where a reactive query follows events up a tree to
  // the entities without a parent, which are in no list.
  for (WorldArchetype &archetype : layout.archetypes) {
    if (archetype.marksOffset)
      continue;
    bool followed = false;
    module.walk([&](QueryOp query) {
      followed |= layout.cascadeFollowsToRoots(query) &&
                  matches(query, archetype.op);
    });
    if (!followed)
      continue;
    archetype.marksOffset = llvm::alignTo(end, kColumnAlignment);
    end = archetype.marksOffset + 8 * archetype.markWords();
    layout.zeroed.push_back(
        {archetype.marksOffset, uint64_t(8 * archetype.markWords())});
  }
  // The marks of a tree that some reactive query follows events down.
  auto placeMarks = [&](WorldRelation &relation, int64_t bits) {
    bool followed = false;
    module.walk([&](QueryOp query) {
      followed |= query.getCascade() &&
                  query.getCascade().getAttr() ==
                      RelationOp(relation.op).getSymNameAttr() &&
                  layout.cascadeFollowsEvents(query);
    });
    if (!followed)
      return;
    relation.markBits = bits;
    relation.marksOffset = llvm::alignTo(end, kColumnAlignment);
    end = relation.marksOffset + 8 * relation.markWords();
    layout.zeroed.push_back(
        {relation.marksOffset, uint64_t(8 * relation.markWords())});
  };
  for (WorldRelation &relation : layout.relations) {
    RelationOp op = relation.op;
    StringAttr name = op.getSymNameAttr();
    bool hasIn = false, hasOut = false, hasDead = false;
    module.walk([&](EdgesOp edges) {
      if (edges.getRelationAttr().getAttr() != name)
        return;
      hasIn |= !edges.isOut();
      hasOut |= edges.isOut();
    });
    // A tree is read from child to parent (`up`) and, to order it, from
    // parent to children.
    if (relation.tree)
      hasIn = hasOut = true;
    relation.byTarget = hasIn && !hasOut;
    module.walk([&](DisconnectOp disconnect) {
      hasDead |= disconnect->getParentOfType<EdgesOp>()
                     .getRelationAttr()
                     .getAttr() == name;
    });
    // Mended in place where systems change it (see endsOffset): its
    // room is marked dead. Not where a C host reads and connects edges
    // (a program without `main`), which takes the table as edges side by
    // side.
    bool mended = false;
    bool hosted = module.getOps<MainOp>().empty();
    if (!relation.tree && !relation.linked && !hosted) {
      mended = hasDead;
      module.walk([&](ConnectOp connect) {
        mended |= connect.getRelationAttr().getAttr() == name &&
                  connect->getParentOfType<SystemOp>();
      });
      hasDead |= mended;
    }
    relation.offsetBits = relation.capacity < (int64_t(1) << 31) &&
                                  layout.entityKeys < (int64_t(1) << 31)
                              ? 32
                              : 64;
    relation.slots = relation.capacity;
    // A tree that is not sorted: a slot per entity key, linked.
    if (relation.linked) {
      int64_t keys = layout.entityKeys;
      relation.slots = keys;
      auto perKey = [&](uint64_t bytes) {
        uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
        end = offset + bytes * keys;
        return offset;
      };
      uint64_t idBytes = scheme.idBits / 8, link = relation.offsetBits / 8;
      relation.sourceOffset = perKey(idBytes);
      relation.targetOffset = perKey(idBytes);
      for (auto [fieldName, typeAttr] :
           llvm::zip(op.getFieldNames(), op.getFieldTypes())) {
        Type type = cast<TypeAttr>(typeAttr).getValue();
        uint64_t bytes = storageBytes(type);
        if (bytes == 0)
          return op.emitOpError("field ")
                 << fieldName << " has type " << type
                 << ", which world storage does not support";
        relation.fields.push_back(
            {name, cast<StringAttr>(fieldName), type, perKey(bytes)});
      }
      if (hasDead)
        relation.deadOffset = perKey(1);
      relation.firstChildOffset = perKey(link);
      relation.lastChildOffset = perKey(link);
      relation.childCountOffset = perKey(link);
      relation.nextSiblingOffset = perKey(link);
      relation.previousSiblingOffset = perKey(link);
      relation.positionOffset = perKey(link);
      // A slot's owner says whether it holds an edge, 0 for none, from the
      // start. (The links are made when the tree is first built, which is
      // before anything follows them: a new world's trees are unclean.)
      layout.zeroed.push_back({relation.sourceOffset, idBytes * keys});
      relation.orderCapacity = 2 * relation.capacity;
      // (A mark per place of the list, or of an order worked out.)
      placeMarks(relation, relation.walkOrderOffset
                               ? relation.walkCapacity()
                               : relation.orderCapacity);
      auto perEdge = [&](uint64_t bytes) {
        uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
        end = offset + bytes * relation.orderCapacity;
        return offset;
      };
      relation.orderOffset = perEdge(idBytes);
      relation.orderParentOffset = perEdge(idBytes);
      if (scheme.hasIds()) {
        relation.orderLocationOffset = perEdge(scheme.locationBits / 8);
        relation.orderParentLocationOffset =
            perEdge(scheme.locationBits / 8);
      }
      continue;
    }
    auto place = [&](uint64_t bytes, int64_t elements) {
      uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
      end = offset + bytes * elements;
      return offset;
    };
    int64_t edges = relation.capacity;
    int64_t keys = layout.entityKeys;
    uint64_t idBytes = scheme.idBits / 8, offsetBytes = relation.offsetBits / 8;
    relation.sourceOffset = place(idBytes, edges);
    relation.targetOffset = place(idBytes, edges);
    for (auto [fieldName, typeAttr] :
         llvm::zip(op.getFieldNames(), op.getFieldTypes())) {
      Type type = cast<TypeAttr>(typeAttr).getValue();
      uint64_t bytes = storageBytes(type);
      if (bytes == 0)
        return op.emitOpError("field ")
               << fieldName << " has type " << type
               << ", which world storage does not support";
      relation.fields.push_back(
          {name, cast<StringAttr>(fieldName), type, place(bytes, edges)});
    }
    if (hasDead)
      relation.deadOffset = place(1, edges);
    relation.sortedOffset = place(offsetBytes, keys + 1);
    if (hasIn && hasOut) {
      relation.indexOffset = place(offsetBytes, keys + 1);
      relation.indexEdgesOffset = place(offsetBytes, edges);
      // (Which fields an edge loop writes: those are read at the edge's own
      // place, the others from their copies in the order of the index.)
      llvm::StringSet<> written;
      module.walk([&](EdgesOp loop) {
        if (loop.getRelationAttr().getAttr() != name)
          return;
        for (Operation *user : loop.getBody().front().getArgument(0).getUsers())
          if (auto set = dyn_cast<SetOp>(user))
            written.insert(set.getFieldAttr().getValue());
      });
      for (const WorldColumn &field : relation.fields)
        relation.copied.push_back(!written.contains(field.field.getValue()));
      // (Whether a loop into an entity goes to an edge's own place: see
      // lowerEdges; or orders them by a field that is written.)
      module.walk([&](EdgesOp loop) {
        if (loop.getRelationAttr().getAttr() != name || loop.isOut())
          return;
        loop.walk([&](DisconnectOp) { relation.positions = true; });
        if (auto field = loop.getOrderFieldAttr())
          relation.positions |= written.contains(field.getValue());
        for (Operation *user :
             loop.getBody().front().getArgument(0).getUsers()) {
          auto get = dyn_cast<GetOp>(user);
          relation.positions |=
              !get || written.contains(get.getFieldAttr().getValue());
        }
      });
    }
    if (mended) {
      relation.endsOffset = place(offsetBytes, keys);
      if (relation.hasIndex()) {
        relation.indexEndsOffset = place(offsetBytes, keys);
        if (relation.positions)
          relation.slotOffset = place(offsetBytes, edges);
      }
      // (Edges changed since the last sort anew, why the last mending did
      // not mend, what mending moved, the keys the runs are given up to, and
      // whether the room in them pays: see devices/edges.c's SPEC_MENDS.)
      relation.mendsOffset = place(8, 7);
    }
    // The orders an index of the relation keeps, where loops read them:
    // by its field (`by s.field`) or by the other end (`where v == b`), in
    // the table's runs or the index's.
    if (auto ordered = op->getAttrOfType<ArrayAttr>("ordered_by")) {
      module.walk([&](EdgesOp loop) {
        if (loop.getRelationAttr().getAttr() != name)
          return;
        StringRef by;
        if (auto field = loop.getOrderFieldAttr())
          by = field.getValue();
        else if (loop.getSlicePart("other"))
          by = loop.isOut() ? "target" : "source";
        if (by.empty() || !llvm::any_of(ordered, [&](Attribute a) {
              return cast<StringAttr>(a).getValue() == by;
            }))
          return;
        bool table = relation.isSorted(!loop.isOut());
        if (relation.findOrder(by, table))
          return;
        WorldRelation::EdgeOrder order{StringAttr::get(op->getContext(), by),
                                       table, 0, 0};
        order.orderOffset = place(offsetBytes, edges);
        order.cleanOffset = place(8, 1);
        relation.orders.push_back(order);
      });
    }
    relation.cursorOffset = place(offsetBytes, keys);
    relation.sourceScratchOffset = place(idBytes, edges);
    relation.targetScratchOffset = place(idBytes, edges);
    for (const WorldColumn &field : relation.fields)
      relation.fieldScratchOffsets.push_back(
          place(storageBytes(field.type), edges));
    if (relation.tree) {
      relation.orderCapacity = edges;
      relation.orderOffset = place(idBytes, edges);
      relation.orderParentOffset = place(idBytes, edges);
      // (A mark per row of the one archetype, or per place of an order
      // worked out for a query that follows its events in that.)
      int64_t rows = relation.sortedArchetype() >= 0
                         ? layout.archetypes[relation.sortedArchetype()].capacity
                         : 0;
      bool byWalk = false;
      module.walk([&](QueryOp query) {
        byWalk |= query.getCascade() &&
                  query.getCascade().getAttr() ==
                      RelationOp(relation.op).getSymNameAttr() &&
                  layout.cascadeFollowsByWalk(query);
      });
      if (byWalk)
        placeMarks(relation, std::max(rows, relation.walkCapacity()));
      else if (rows)
        placeMarks(relation, rows);
      if (relation.sortedArchetypes.size() > 1) {
        relation.rowOrderOffset = place(scheme.locationBits / 8, edges);
        relation.rowOrderParentOffset = place(scheme.locationBits / 8, edges);
      }
    }
  }

  // Buffers: a column per field. And the rows appended inside queries:
  // per row whether it added one, and the values, for each archetype the
  // query matches.
  auto placeBuffer = [&](WorldBuffer &buffer) {
    BufferOp op(buffer.op);
    for (auto [fieldName, typeAttr] :
         llvm::zip(op.getFieldNames(), op.getFieldTypes())) {
      Type type = cast<TypeAttr>(typeAttr).getValue();
      uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
      end = offset + storageBytes(type) * buffer.rows;
      buffer.fields.push_back(
          {op.getSymNameAttr(), cast<StringAttr>(fieldName), type, offset});
    }
  };
  for (WorldBuffer &buffer : layout.buffers)
    if (!transient(buffer.op))
      placeBuffer(buffer);
  auto placeAppends = [&] {
  module.walk([&](AppendOp append) {
    auto query = append->getParentOfType<QueryOp>();
    if (!query)
      return;
    auto buffer = symbols.lookup<BufferOp>(append.getBufferAttr().getAttr());
    WorldAppend entry;
    for (ArchetypeOp source : getMatchedArchetypes(query)) {
      for (WorldArchetype &archetype : layout.archetypes) {
        if (archetype.op != source)
          continue;
        auto place = [&](uint64_t bytes) {
          uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
          end = offset + bytes * archetype.capacity;
          return offset;
        };
        WorldAppend::Slots slots;
        slots.archetype = archetype.index;
        slots.sentOffset = place(1);
        for (Attribute typeAttr : buffer.getFieldTypes())
          slots.valueOffsets.push_back(
              place(storageBytes(cast<TypeAttr>(typeAttr).getValue())));
        entry.slots.push_back(std::move(slots));
      }
    }
    layout.appends.push_back(std::move(entry));
  });
  };

  // Edges connected inside queries: per row a source, a target and the
  // values, for each archetype the query matches.
  auto placeConnects = [&] {
  module.walk([&](ConnectOp connect) {
    auto query = connect->getParentOfType<QueryOp>();
    if (!query)
      return;
    auto relation = symbols.lookup<RelationOp>(
        connect.getRelationAttr().getAttr());
    WorldConnect entry;
    for (ArchetypeOp source : getMatchedArchetypes(query)) {
      for (WorldArchetype &archetype : layout.archetypes) {
        if (archetype.op != source)
          continue;
        auto place = [&](uint64_t bytes) {
          uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
          end = offset + bytes * archetype.capacity;
          return offset;
        };
        WorldConnect::Buffer buffer;
        buffer.archetype = archetype.index;
        buffer.sourceOffset = place(scheme.idBits / 8);
        buffer.targetOffset = place(scheme.idBits / 8);
        for (Attribute typeAttr : relation.getFieldTypes())
          buffer.valueOffsets.push_back(
              place(storageBytes(cast<TypeAttr>(typeAttr).getValue())));
        entry.buffers.push_back(std::move(buffer));
      }
    }
    layout.connects.push_back(std::move(entry));
  });
  };

  // The rings of the event logs.
  for (WorldLog &log : layout.logs) {
    if (!log.exists())
      continue;
    auto place = [&](uint64_t bytes) {
      uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
      end = offset + bytes * log.capacity;
      return offset;
    };
    log.idsOffset = place(scheme.idBits / 8);
    log.ticksOffset = place(8);
  }

  // The entity table.
  auto placeTable = [&](uint64_t bytes) {
    uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
    end = offset + bytes * layout.entityCapacity;
    return offset;
  };
  if (scheme.hasGenerations())
    layout.generationOffset = placeTable(scheme.generationStorageBits / 8);
  if (scheme.hasIds())
    layout.locationOffset = placeTable(scheme.locationBits / 8);
  // Where there is nothing, for the bodies that are one for all
  // archetypes (those of reactive queries and of queries along a tree):
  // last, and only in a program that has such a query.
  bool anyShared = false;
  module.walk([&](QueryOp query) {
    anyShared |= !getTriggers(query).empty() || query.getCascade();
  });
  if (anyShared) {
    end = llvm::alignTo(end, kColumnAlignment);
    layout.nothingOffset = end;
    layout.zeroed.push_back({end, WorldLayout::kNothingBytes});
    end += WorldLayout::kNothingBytes;
  }
  // Here ends what a saved world holds; the rest is transient.
  layout.savedBytes = llvm::alignTo(end, kArenaAlignment);
  end = layout.savedBytes;
  placeSends();
  placeAppends();
  placeConnects();
  for (WorldResource &resource : layout.resources)
    if (transient(resource.op) && failed(placeResource(resource)))
      return failure();
  for (WorldBuffer &buffer : layout.buffers)
    if (transient(buffer.op)) {
      end = llvm::alignTo(end, 8);
      buffer.countOffset = end;
      end += 8;
    }
  for (WorldBuffer &buffer : layout.buffers)
    if (transient(buffer.op))
      placeBuffer(buffer);
  // Whether a `for` wrote rows of a buffer that were not its entities'
  // own, or went outside a window of it; and of a buffer with windows
  // that entities take, the run of such a `for` and which entity of it
  // took each row (see WorldBuffer).
  llvm::DenseSet<StringAttr> owned, claimed;
  module.walk([&](Operation *op) {
    auto query = op->getParentOfType<QueryOp>();
    if (!query || query.isTurn())
      return;
    if (auto set = dyn_cast<BufferSetOp>(op))
      owned.insert(set.getBufferAttr().getAttr());
    if (auto at = dyn_cast<BufferAtOp>(op); at && at->hasAttr(kWindowAttr))
      owned.insert(at.getBufferAttr().getAttr());
    // (Rows handed to a fn or proc, which says where it goes outside them.)
    if (auto rows = dyn_cast<BufferRowsOp>(op))
      owned.insert(rows.getBufferAttr().getAttr());
    if (auto claim = dyn_cast<BufferClaimOp>(op)) {
      owned.insert(claim.getBufferAttr().getAttr());
      claimed.insert(claim.getBufferAttr().getAttr());
    }
  });
  // (Of the fields read by the name in a `for` that takes windows of the
  // buffer, as its entities' bindings: the rows before it took them.)
  llvm::DenseMap<StringAttr, llvm::SmallSetVector<StringAttr, 4>> readBefore;
  module.walk([&](QueryOp query) {
    if (query.isTurn() || query.getBody().empty())
      return;
    llvm::SmallDenseSet<StringAttr> taken;
    for (auto claim : query.getBody().front().getOps<BufferClaimOp>())
      taken.insert(claim.getBufferAttr().getAttr());
    if (taken.empty())
      return;
    query.getBody().walk([&](BufferAtOp at) {
      StringAttr name = at.getBufferAttr().getAttr();
      if (!at->hasAttr(kWindowAttr) && taken.contains(name))
        readBefore[name].insert(at.getFieldAttr());
    });
  });
  // (Each rank's stretch of an archetype's rows: of every one where any
  // is distributed, as one may be by its rows, see distributedByRows.)
  bool anyDistributed = llvm::any_of(
      layout.archetypes,
      [](const WorldArchetype &archetype) { return archetype.isDistributed(); });
  for (WorldArchetype &archetype : layout.archetypes) {
    if (!anyDistributed)
      continue;
    end = llvm::alignTo(end, 8);
    archetype.rankFirstOffset = end;
    archetype.rankEndOffset = end + 8;
    end += 16;
    if (archetype.isPartitioned()) {
      archetype.partitionCountsOffset = end;
      end += 8 * cast<IntegerAttr>(module->getAttr(WorldLayout::kPartitionsAttr))
                     .getInt();
    }
  }
  for (WorldBuffer &buffer : layout.buffers) {
    StringAttr name = cast<BufferOp>(buffer.op).getSymNameAttr();
    if (!owned.contains(name))
      continue;
    end = llvm::alignTo(end, 8);
    buffer.clashOffset = end;
    buffer.rankLowOffset = end + 8;
    buffer.rankHighOffset = end + 16;
    end += 24;
    if (!claimed.contains(name))
      continue;
    buffer.runOffset = end;
    end += 8;
    buffer.ownerOffset = llvm::alignTo(end, kColumnAlignment) + kStagger;
    end = buffer.ownerOffset + 8 * buffer.rows;
    // (A run is never 0, so a row no run took is no run's.)
    layout.zeroed.push_back({buffer.runOffset, 8});
    layout.zeroed.push_back({buffer.ownerOffset, 8 * uint64_t(buffer.rows)});
    auto read = readBefore.find(name);
    if (read == readBefore.end())
      continue;
    for (StringAttr field : read->second) {
      const WorldColumn *column = buffer.find(field.getValue());
      uint64_t offset = llvm::alignTo(end, kColumnAlignment) + kStagger;
      end = offset + storageBytes(column->type) * buffer.rows;
      buffer.before.push_back({name, field, column->type, offset});
    }
  }
  layout.totalBytes = llvm::alignTo(end, kArenaAlignment);
  return layout;
}

std::vector<WorldArray> WorldLayout::arrays() const {
  std::vector<WorldArray> all;
  auto add = [&](uint64_t offset, StringRef kind, StringRef owner,
                 StringRef part, StringRef leaf = "") {
    if (offset)
      all.push_back(
          {offset, kind.str(), owner.str(), part.str(), leaf.str()});
  };
  auto columnName = [](const WorldColumn &column) {
    return column.isStamp()      ? std::string("stamp")
           : column.isPresence() ? std::string("present?")
                                 : column.field.getValue().str();
  };
  for (const WorldArchetype &archetype : archetypes) {
    std::string name = ArchetypeOp(archetype.op).getSymName().str();
    auto mine = [&](uint64_t offset, StringRef part) {
      add(offset, "archetype", name, part);
    };
    for (const WorldColumn &column : archetype.columns)
      add(column.offset, "archetype", name, column.component.getValue(),
          columnName(column));
    mine(archetype.idOffset, "ids");
    mine(archetype.pendingOffset, "pending");
    mine(archetype.pendingCountOffset, "pending");
    mine(archetype.pendingActionOffset, "pending");
    mine(archetype.rankFirstOffset, "ranks");
    mine(archetype.rankEndOffset, "ranks");
    mine(archetype.partitionCountsOffset, "partitions");
    mine(archetype.rootCountOffset, "tree");
    mine(archetype.parentRowOffset, "tree");
    mine(archetype.parentLocationOffset, "tree");
    mine(archetype.childBeginOffset, "tree");
    mine(archetype.childEndOffset, "tree");
    for (auto [begin, end] : archetype.childRangeOffsets) {
      mine(begin, "tree");
      mine(end, "tree");
    }
    mine(archetype.marksOffset, "marks");
    mine(archetype.beforeIdOffset, "events");
    mine(archetype.afterIdOffset, "events");
    mine(archetype.connectedRowOffset, "tree");
    mine(archetype.levelStartOffset, "tree");
    mine(archetype.newRowOffset, "scratch");
    for (uint64_t offset : archetype.columnScratchOffsets)
      mine(offset, "scratch");
    mine(archetype.idScratchOffset, "scratch");
    for (const WorldMove &move : archetype.moves)
      for (const WorldColumn &value : move.values)
        add(value.offset, "archetype", name, "moves",
            move.component.getValue());
  }
  for (const WorldResource &resource : resources)
    for (const WorldResourceField &field : resource.fields)
      add(field.offset, "unique", ResourceOp(resource.op).getSymName(),
          field.field.getValue());
  for (auto [i, apply] : llvm::enumerate(applies)) {
    std::string name = "sends " + std::to_string(i);
    for (const WorldApplyBuffer &buffer : apply.buffers) {
      add(buffer.idOffset, "query", name, "targets");
      add(buffer.valueOffset, "query", name, "values");
    }
    add(apply.edgeIdOffset, "query", name, "targets");
    add(apply.edgeValueOffset, "query", name, "values");
  }
  for (auto [i, connect] : llvm::enumerate(connects)) {
    std::string name = "connects " + std::to_string(i);
    for (const WorldConnect::Buffer &buffer : connect.buffers) {
      add(buffer.sourceOffset, "query", name, "sources");
      add(buffer.targetOffset, "query", name, "targets");
      for (uint64_t offset : buffer.valueOffsets)
        add(offset, "query", name, "values");
    }
  }
  for (auto [i, append] : llvm::enumerate(appends)) {
    std::string name = "appends " + std::to_string(i);
    for (const WorldAppend::Slots &slots : append.slots) {
      add(slots.sentOffset, "query", name, "sent");
      for (uint64_t offset : slots.valueOffsets)
        add(offset, "query", name, "values");
    }
  }
  for (const WorldRelation &relation : relations) {
    std::string name = RelationOp(relation.op).getSymName().str();
    auto mine = [&](uint64_t offset, StringRef part) {
      add(offset, "relation", name, part);
    };
    mine(relation.countOffset, "count");
    mine(relation.cleanOffset, "count");
    mine(relation.sourceOffset, "sources");
    mine(relation.targetOffset, "targets");
    for (const WorldColumn &field : relation.fields)
      add(field.offset, "relation", name, "fields", columnName(field));
    mine(relation.deadOffset, "dead");
    mine(relation.sortedOffset, "sorted");
    mine(relation.indexOffset, "index");
    mine(relation.indexEdgesOffset, "index");
    mine(relation.endsOffset, "ends");
    mine(relation.indexEndsOffset, "ends");
    mine(relation.slotOffset, "slots");
    mine(relation.mendsOffset, "mends");
    mine(relation.cursorOffset, "scratch");
    mine(relation.sourceScratchOffset, "scratch");
    mine(relation.targetScratchOffset, "scratch");
    for (uint64_t offset : relation.fieldScratchOffsets)
      mine(offset, "scratch");
    for (const WorldRelation::EdgeOrder &order : relation.orders) {
      add(order.orderOffset, "relation", name, "orders",
          order.field.getValue());
      add(order.cleanOffset, "relation", name, "orders",
          order.field.getValue());
    }
    for (uint64_t offset :
         {relation.firstChildOffset, relation.lastChildOffset,
          relation.childCountOffset, relation.nextSiblingOffset,
          relation.previousSiblingOffset, relation.positionOffset})
      mine(offset, "links");
    for (uint64_t offset :
         {relation.sequenceOffset, relation.orderKeysOffset,
          relation.orderOffset, relation.orderParentOffset,
          relation.sortedCountOffset, relation.orderLocationOffset,
          relation.orderParentLocationOffset, relation.staleOffset,
          relation.connectedOffset, relation.orderCountOffset,
          relation.depthOffset})
      mine(offset, "order");
    for (uint64_t offset :
         {relation.walkOrderOffset, relation.walkParentsOffset,
          relation.walkSizesOffset, relation.walkCursorsOffset,
          relation.walkStateOffset, relation.walkPlacesOffset,
          relation.rowOrderOffset, relation.rowOrderParentOffset})
      mine(offset, "walk");
    for (uint64_t offset :
         {relation.siblingTicksOffset, relation.siblingsBeforeOffset,
          relation.siblingsAfterOffset, relation.childTicksOffset,
          relation.childCountsOffset, relation.siblingIdsBeforeOffset,
          relation.siblingIdsAfterOffset, relation.reachStackOffset,
          relation.touchedOffset, relation.touchedTicksOffset,
          relation.touchedStateOffset, relation.marksOffset})
      mine(offset, "events");
  }
  for (const WorldBuffer &buffer : buffers) {
    BufferOp op(buffer.op);
    std::string name = op.getSymName().str();
    StringRef kind = op->hasAttr("ent.index") || buffer.set ||
                             op->hasAttr(kIndexedAttr)
                         ? "index"
                         : "buffer";
    add(buffer.countOffset, kind, name, "count");
    for (const WorldColumn &field : buffer.fields)
      add(field.offset, kind, name, "rows", columnName(field));
    for (const WorldColumn &field : buffer.before)
      add(field.offset, kind, name, "before", columnName(field));
    add(buffer.clashOffset, kind, name, "windows");
    add(buffer.runOffset, kind, name, "windows");
    add(buffer.ownerOffset, kind, name, "windows");
    add(buffer.rankLowOffset, kind, name, "ranks");
    add(buffer.rankHighOffset, kind, name, "ranks");
  }
  for (auto [i, log] : llvm::enumerate(logs)) {
    if (!log.exists())
      continue;
    std::string name = "log " + std::to_string(i);
    uint64_t idBytes = entities.idBits / 8;
    for (int64_t s = 0; s < log.segments; ++s) {
      add(log.idsOffset + uint64_t(s * log.segmentCapacity) * idBytes, "log",
          name, "ids");
      add(log.ticksOffset + uint64_t(s * log.segmentCapacity) * 8, "log",
          name, "ticks");
    }
    add(log.countsOffset, "log", name, "counts");
    add(log.endsOffset, "log", name, "counts");
    for (uint64_t offset : log.readerOffsets)
      add(offset, "log", name, "readers");
  }
  add(tickOffset, "world", "ticks", "tick");
  for (uint64_t offset : reactiveOffsets)
    add(offset, "world", "ticks", "last ticks");
  add(nothingOffset, "world", "nothing", "nothing");
  add(nextSlotOffset, "entities", "entities", "free slots");
  add(freeHeadOffset, "entities", "entities", "free slots");
  add(generationOffset, "entities", "entities", "generations");
  add(locationOffset, "entities", "entities", "locations");
  llvm::stable_sort(all, [](const WorldArray &a, const WorldArray &b) {
    return a.offset < b.offset;
  });
  return all;
}

//===----------------------------------------------------------------------===//
// Saving a world
//===----------------------------------------------------------------------===//

SmallVector<WorldPart, 0> WorldLayout::savedParts(std::string &why) const {
  // What is not written whole: columns and buffers (their rows in use
  // only). What is transient is after `savedBytes`, and nothing of it is
  // written.
  struct Special {
    uint64_t offset, bytes, countOffset, each;
    bool skip;
  };
  SmallVector<Special, 0> special;
  auto transient = [](Operation *op) {
    return op->hasAttr(kTransientAttr);
  };
  auto bytesOf = [&](Type type) -> uint64_t {
    if (isa<EntityType>(type))
      return entities.idBits / 8;
    return getStorageBytes(type);
  };
  for (const WorldArchetype &archetype : archetypes) {
    uint64_t count = 8 * archetype.index;
    for (const WorldColumn &column : archetype.columns) {
      if (isa<StringType>(column.type)) {
        why = ("'" + column.component.getValue() + "." +
               column.field.getValue() + "' is a text of any length")
                  .str();
        return {};
      }
      uint64_t each = bytesOf(column.type);
      special.push_back(
          {column.offset, each * archetype.capacity, count, each, false});
    }
    if (entities.hasIds() && archetype.idOffset)
      special.push_back({archetype.idOffset,
                         uint64_t(entities.idBits / 8) * archetype.capacity,
                         count, entities.idBits / 8, false});
  }
  for (const WorldResource &resource : resources)
    for (const WorldResourceField &field : resource.fields) {
      if (transient(resource.op)) {
        // (After `savedBytes`: no part of what is saved.)
      } else if (isa<StringType>(field.type)) {
        why = ("'" + ResourceOp(resource.op).getSymName() + "." +
               field.field.getValue() + "' is a text of any length")
                  .str();
        return {};
      }
    }
  for (const WorldBuffer &buffer : buffers) {
    if (transient(buffer.op))
      continue;
    for (const WorldColumn &column : buffer.fields) {
      uint64_t each = bytesOf(column.type);
      special.push_back({column.offset, each * buffer.rows,
                         buffer.countOffset, each, false});
    }
  }
  // (The entity table: the slots that were ever used.)
  if (entities.hasGenerations() && generationOffset)
    special.push_back(
        {generationOffset,
         uint64_t(entities.generationStorageBits / 8) * entityCapacity,
         nextSlotOffset, entities.generationStorageBits / 8, false});
  if (entities.hasIds() && locationOffset)
    special.push_back({locationOffset,
                       uint64_t(entities.locationBits / 8) * entityCapacity,
                       nextSlotOffset, entities.locationBits / 8, false});
  llvm::sort(special, [](const Special &a, const Special &b) {
    return a.offset < b.offset;
  });

  SmallVector<WorldPart, 0> parts;
  uint64_t at = 0;
  auto whole = [&](uint64_t to) {
    if (to > at)
      parts.push_back({at, to - at});
    at = std::max(at, to);
  };
  for (const Special &entry : special) {
    if (entry.bytes == 0)
      continue;
    // (Before a column is room that nothing is in: columns are set apart
    // by it. It is left out where nothing else was put there.)
    uint64_t before = entry.offset >= kStagger ? entry.offset - kStagger : 0;
    whole(entry.each && before >= at ? before : entry.offset);
    at = std::max(at, entry.offset);
    if (!entry.skip)
      parts.push_back(
          {entry.offset, entry.bytes, entry.countOffset, entry.each});
    at = std::max(at, entry.offset + entry.bytes);
  }
  whole(savedBytes);
  return parts;
}

uint64_t WorldLayout::savedFingerprint() const {
  std::string text;
  llvm::raw_string_ostream os(text);
  // (Of what is saved only: what is transient is neither named here nor
  // in the way of anything that is, so it changes nothing.)
  os << savedBytes << ";";
  // A field's type; of an enum also its cases, in order, for a saved field
  // holds a case's number: with another case before it, a rock would come
  // back as a ship. (So too the fns and procs a field may hold, which are
  // kept as an enum of their names.)
  auto type = [&](Operation *op, Type type) {
    os << type;
    auto named = dyn_cast<EnumType>(type);
    if (!named)
      return;
    auto cases = SymbolTable::lookupNearestSymbolFrom<EnumOp>(op,
                                                              named.getName());
    if (!cases)
      return;
    os << "[";
    llvm::interleave(cases.getCases().getAsValueRange<StringAttr>(), os, "|");
    os << "]";
  };
  for (const WorldArchetype &archetype : archetypes) {
    os << ArchetypeOp(archetype.op).getSymName() << ":" << archetype.capacity;
    for (const WorldColumn &column : archetype.columns) {
      os << "," << column.component.getValue() << "."
         << column.field.getValue() << ":";
      type(archetype.op, column.type);
      os << "@" << column.offset;
    }
    os << ";";
  }
  for (const WorldResource &resource : resources) {
    if (resource.op->hasAttr(kTransientAttr))
      continue;
    os << ResourceOp(resource.op).getSymName();
    for (const WorldResourceField &field : resource.fields) {
      os << "," << field.field.getValue() << ":";
      type(resource.op, field.type);
      os << "@" << field.offset;
    }
    os << ";";
  }
  for (const WorldBuffer &buffer : buffers) {
    if (buffer.op->hasAttr(kTransientAttr))
      continue;
    os << cast<BufferOp>(buffer.op).getSymName() << ":" << buffer.capacity;
    for (const WorldColumn &column : buffer.fields) {
      os << "," << column.field.getValue() << ":";
      type(buffer.op, column.type);
      os << "@" << column.offset;
    }
    os << ";";
  }
  for (const WorldRelation &relation : relations) {
    os << RelationOp(relation.op).getSymName() << ":" << relation.capacity;
    // (Where the fields lie is in the parts, below.)
    for (const WorldColumn &column : relation.fields) {
      os << "," << column.field.getValue() << ":";
      type(relation.op, column.type);
    }
    os << ";";
  }
  std::string why;
  for (const WorldPart &part : savedParts(why))
    os << part.offset << "+" << part.bytes << "/" << part.each << "#"
       << part.countOffset << ";";
  // (FNV-1a.)
  uint64_t hash = 0xcbf29ce484222325ull;
  for (char c : os.str()) {
    hash ^= uint8_t(c);
    hash *= 0x100000001b3ull;
  }
  return hash;
}
