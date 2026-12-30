//===- OneThread.cpp - What one thread does that all could share ----------===//
//
// A remark at each `for` that runs on one thread for something short in it
// (it destroys an entity, say) while something long in it (a `for` over
// other entities) would run on all (see EntOneThread in Passes.td).
//
//===----------------------------------------------------------------------===//

#include "Ent/Fusion.h"
#include "Ent/Passes.h"
#include "Ent/Structure.h"
#include "Ent/World.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::ent {
#define GEN_PASS_DEF_ENTONETHREAD
#include "Ent/Passes.h.inc"
} // namespace mlir::ent

using namespace mlir;
using namespace mlir::ent;

namespace {

/// The systems that run over and over: of a schedule that is not only run
/// once, by the world or by main outside its loops.
llvm::DenseSet<Attribute> systemsRepeated(ModuleOp module) {
  llvm::DenseSet<Attribute> repeated, often;
  module.walk([&](CallOp call) {
    if (!isa<MainOp>(call->getParentOp()))
      repeated.insert(call.getScheduleAttr().getAttr());
  });
  module.walk([&](RunOp run) {
    auto schedule = run->getParentOfType<ScheduleOp>();
    if (!schedule || repeated.contains(schedule.getSymNameAttr()))
      often.insert(run.getSystemAttr().getAttr());
  });
  return often;
}

/// Why `op` holds the `for` it is in to one thread, as what the `for`
/// does ("destroys entities"); empty where it does not.
std::string holds(Operation *op, ArrayRef<ArchetypeOp> matched) {
  if (isa<DespawnOp>(op))
    return "destroys entities";
  if (isa<SpawnOp>(op))
    return "spawns entities";
  auto moves = [&](FlatSymbolRefAttr component, bool add) {
    return llvm::any_of(matched, [&](ArchetypeOp archetype) {
      return classifyChange(archetype, component, add).isStructural();
    });
  };
  if (auto add = dyn_cast<AddOp>(op);
      add && moves(add.getComponentAttr(), true))
    return "adds a component";
  if (auto remove = dyn_cast<RemoveOp>(op);
      remove && moves(remove.getComponentAttr(), false))
    return "removes a component";
  if (isa<WriteOp>(op))
    return "gives a unique a value";
  if (auto invoke = dyn_cast<InvokeOp>(op); invoke && invoke.getProc())
    return "calls " + invoke.getCallee().str();
  return "";
}

/// Whether all `loop` does is to read, to work something out of it and to
/// write fields of the entity the `for` around visits: what may be done
/// for many entities at once, in a `for` of its own.
bool onlySearches(Operation *loop) {
  return !loop->walk([&](Operation *op) {
                if (isa<GetOp, SetOp, ReadOp, LookupOp, HasOp, EntityOp,
                        BufferLenOp, BufferAtOp, IndexGetOp, YieldOp, EachOp>(
                        op) ||
                    isa_and_nonnull<arith::ArithDialect, scf::SCFDialect>(
                        op->getDialect()) ||
                    isMemoryEffectFree(op))
                  return WalkResult::advance();
                if (auto invoke = dyn_cast<InvokeOp>(op);
                    invoke && !invoke.getProc())
                  return WalkResult::advance();
                return WalkResult::interrupt();
              })
              .wasInterrupted();
}

/// Whether what `loop` starts from (within `query`) is worked out without
/// what one of `held` gave back or wrote.
bool startsFree(Operation *loop, QueryOp query,
                const llvm::SmallPtrSetImpl<Operation *> &held) {
  SmallVector<Operation *> next;
  llvm::SmallPtrSet<Operation *, 16> seen;
  llvm::DenseSet<Attribute> written;
  for (Operation *op : held)
    if (auto write = dyn_cast<WriteOp>(op))
      written.insert(write.getResourceAttr().getAttr());
  bool free = true;
  auto ask = [&](Operation *op) {
    for (Value operand : op->getOperands())
      if (Operation *from = operand.getDefiningOp();
          from && query->isProperAncestor(from))
        next.push_back(from);
  };
  auto take = [&](Operation *op) {
    op->walk([&](Operation *inner) {
      ask(inner);
      free &= !held.contains(inner);
      if (auto read = dyn_cast<ReadOp>(inner))
        free &= !written.contains(read.getResourceAttr().getAttr());
    });
  };
  take(loop);
  // (And the conditions it is under.)
  for (Operation *around = loop->getParentOp(); around != query;
       around = around->getParentOp())
    ask(around);
  while (!next.empty() && free) {
    Operation *op = next.pop_back_val();
    if (seen.insert(op).second)
      take(op);
  }
  return free;
}

/// The rows of the buffer a loop goes along (`for r in Rows`), or none.
std::optional<StringRef> bufferOf(Operation *loop) {
  auto length = [](Region &region) -> std::optional<StringRef> {
    std::optional<StringRef> found;
    region.walk([&](BufferLenOp len) {
      found = len.getBuffer();
      return WalkResult::interrupt();
    });
    return found;
  };
  if (auto turns = dyn_cast<scf::WhileOp>(loop))
    return length(turns.getBefore());
  if (auto turns = dyn_cast<scf::ForOp>(loop)) {
    Value bound = turns.getUpperBound();
    while (Operation *from = bound.getDefiningOp()) {
      if (auto len = dyn_cast<BufferLenOp>(from))
        return len.getBuffer();
      if (!isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
               arith::ExtUIOp>(from))
        break;
      bound = from->getOperand(0);
    }
  }
  return std::nullopt;
}

/// The place of `op`: "pond.ent:63:7", and its line.
std::string placeOf(Operation *op, unsigned *line = nullptr) {
  std::string place;
  op->getLoc()->walk([&](Location inner) {
    auto file = dyn_cast<FileLineColLoc>(inner);
    if (!file)
      return WalkResult::advance();
    place = (llvm::sys::path::filename(file.getFilename().getValue()) + ":" +
             Twine(file.getLine()) + ":" + Twine(file.getColumn()))
                .str();
    if (line)
      *line = file.getLine();
    return WalkResult::interrupt();
  });
  return place;
}

struct EntOneThread
    : public mlir::ent::impl::EntOneThreadBase<EntOneThread> {
  using EntOneThreadBase::EntOneThreadBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (failed(inferArchetypes(module)))
      return signalPassFailure();
    FailureOr<WorldLayout> layout = WorldLayout::compute(module);
    if (failed(layout))
      return signalPassFailure();
    llvm::DenseMap<Operation *, int64_t> room;
    for (const WorldArchetype &archetype : layout->archetypes)
      room[archetype.op] = archetype.capacity;

    // (Of a trace: how long each place's loops took, and how often.)
    llvm::StringMap<std::pair<double, double>> took;
    double run = 0;
    if (!times.empty()) {
      auto read = llvm::MemoryBuffer::getFile(times);
      llvm::Expected<llvm::json::Value> parsed =
          read ? llvm::json::parse((*read)->getBuffer())
               : llvm::Expected<llvm::json::Value>(
                     llvm::errorCodeToError(read.getError()));
      if (!parsed) {
        module.emitError("cannot read the trace's times ")
            << times << ": " << llvm::toString(parsed.takeError());
        return signalPassFailure();
      }
      if (const llvm::json::Object *object = parsed->getAsObject()) {
        run = object->getNumber("run").value_or(0);
        if (const llvm::json::Object *places = object->getObject("places"))
          for (const auto &[place, value] : *places)
            took[place.str()].first = value.getAsNumber().value_or(0);
        if (const llvm::json::Object *calls = object->getObject("calls"))
          for (const auto &[place, value] : *calls)
            took[place.str()].second = value.getAsNumber().value_or(0);
      }
    }

    llvm::DenseSet<Attribute> often = systemsRepeated(module);
    module.walk([&](QueryOp query) {
      auto system = query->getParentOfType<SystemOp>();
      if (!system || system.getGpu() ||
          !often.contains(system.getSymNameAttr()) || !whyOneThread(query))
        return;
      auto [spent, calls] = took.lookup(placeOf(query));
      if (!times.empty() &&
          (spent < worth * run || spent < worthCall * std::max(calls, 1.0)))
        return;
      SmallVector<ArchetypeOp> matched = getMatchedArchetypes(query);
      uint64_t visits = 0;
      for (ArchetypeOp archetype : matched)
        visits = llvm::SaturatingAdd(visits, uint64_t(room.lookup(archetype)));
      // What holds it to one thread; each thing once.
      SmallVector<std::string> does;
      llvm::SmallPtrSet<Operation *, 8> held;
      Operation *first = nullptr;
      query.getBody().walk([&](Operation *op) {
        std::string what = holds(op, matched);
        if (what.empty())
          return;
        held.insert(op);
        first = first ? first : op;
        if (!llvm::is_contained(does, what))
          does.push_back(what);
      });
      if (does.empty())
        return;
      // The longest search in it that would run on all.
      Operation *search = nullptr;
      uint64_t most = 0;
      std::string through;
      query.getBody().walk<WalkOrder::PreOrder>([&](Operation *loop) {
        uint64_t rows = 0;
        std::string of;
        if (auto each = dyn_cast<EachOp>(loop)) {
          for (const WorldArchetype &archetype : layout->archetypes)
            if (matches(each, ArchetypeOp(archetype.op)))
              rows = llvm::SaturatingAdd(rows, uint64_t(archetype.capacity));
          of = "entities";
        } else if (std::optional<StringRef> name = bufferOf(loop)) {
          for (const WorldBuffer &buffer : layout->buffers)
            if (BufferOp(buffer.op).getSymName() == *name)
              rows = buffer.capacity;
          of = ("rows of " + name->rsplit('.').second).str();
          if (!name->contains('.'))
            of = ("rows of " + *name).str();
        }
        if (rows <= most || !onlySearches(loop) ||
            !startsFree(loop, query, held))
          return;
        search = loop;
        most = rows;
        through = of;
      });
      // (How many it really visits only a trace knows. A `for` that draws
      // or gives a unique a value is mostly over one entity, the player
      // or a window's one chart, whatever there is room for; one that
      // changes which entities there are is over many.)
      bool changes = llvm::any_of(held, [](Operation *op) {
        return isa<DespawnOp, SpawnOp, AddOp, RemoveOp>(op);
      });
      bool lengthy = search && changes &&
                     llvm::SaturatingMultiply(visits, most) >= uint64_t(least);
      if (times.empty() && !lengthy)
        return;
      InFlightDiagnostic remark =
          query.emitRemark("runs on one thread, as it ")
          << llvm::join(does, " and ");
      if (!times.empty()) {
        std::string text;
        llvm::raw_string_ostream(text)
            << " (" << llvm::format("%.1f", spent / 1000.0) << " ms of the "
            << llvm::format("%.1f", run / 1000.0) << " traced)";
        remark << text;
      }
      if (search) {
        unsigned line = 0;
        placeOf(search, &line);
        remark << "; the search in line " << line << ", through up to "
               << most << " " << through
               << " each time, would run on all in a 'for' of its own, that "
                  "keeps what it finds in a field for this one";
      } else {
        remark << "; what is long in it would run on all in a 'for' of its "
                  "own, that keeps what it finds in a field for this one";
      }
      remark.attachNote(first->getLoc()) << "this holds it to one thread";
    });
  }
};

} // namespace
