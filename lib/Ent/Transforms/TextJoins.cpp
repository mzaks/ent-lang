//===- TextJoins.cpp - Texts copied at every turn of a loop ---------------===//
//
// A remark at each `+=` in a loop that copies all the text it adds to
// (see EntTextJoins in Passes.td).
//
//===----------------------------------------------------------------------===//

#include "Ent/EntOps.h"
#include "Ent/Passes.h"

#include "TextAppends.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::ent {
#define GEN_PASS_DEF_ENTTEXTJOINS
#include "Ent/Passes.h.inc"
} // namespace mlir::ent

using namespace mlir;
using namespace mlir::ent;

namespace {

/// What `value`, a text, may be, or be the start of: what a join adds to,
/// what an `if` gives or a loop carries, what a fn was handed.
void comesFrom(Value value, SmallVectorImpl<Value> &from) {
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument) {
    Operation *def = value.getDefiningOp();
    unsigned i = cast<OpResult>(value).getResultNumber();
    if (auto join = dyn_cast<TextJoinOp>(def)) {
      from.push_back(join.getLhs());
    } else if (auto keep = dyn_cast<TextKeepOp>(def)) {
      from.push_back(keep.getValue());
    } else if (auto own = dyn_cast<TextOwnOp>(def)) {
      from.push_back(own.getValue());
    } else if (auto branch = dyn_cast<scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return;
      from.push_back(branch.thenYield().getOperand(i));
      from.push_back(branch.elseYield().getOperand(i));
    } else if (auto loop = dyn_cast<scf::ForOp>(def)) {
      from.push_back(loop.getInitArgs()[i]);
      from.push_back(loop.getYieldedValues()[i]);
    } else if (auto loop = dyn_cast<scf::WhileOp>(def)) {
      from.push_back(loop.getConditionOp().getArgs()[i]);
    } else if (auto invoke = dyn_cast<InvokeOp>(def)) {
      auto function = SymbolTable::lookupNearestSymbolFrom<FunctionOp>(
          invoke, invoke.getCalleeAttr());
      auto handed = function ? function->getAttrOfType<DenseI32ArrayAttr>(
                                   "ent.handed")
                             : DenseI32ArrayAttr();
      if (handed && i >= invoke.getNumResults() - handed.size())
        from.push_back(invoke->getOperand(
            handed[i - (invoke.getNumResults() - handed.size())]));
    }
    return;
  }
  Operation *parent = argument.getOwner()->getParentOp();
  unsigned i = argument.getArgNumber();
  if (auto loop = dyn_cast_or_null<scf::ForOp>(parent)) {
    if (i == 0)
      return;
    from.push_back(loop.getInitArgs()[i - 1]);
    from.push_back(loop.getYieldedValues()[i - 1]);
  } else if (auto loop = dyn_cast_or_null<scf::WhileOp>(parent)) {
    if (argument.getOwner() == loop.getBeforeBody()) {
      from.push_back(loop.getInits()[i]);
      from.push_back(loop.getYieldOp().getOperand(i));
    } else {
      from.push_back(loop.getConditionOp().getArgs()[i]);
    }
  }
}

/// All that `value` comes from, itself too, but for what is behind `end`.
llvm::SetVector<Value> allFrom(Value value, Value end = Value()) {
  llvm::SetVector<Value> all;
  all.insert(value);
  for (unsigned at = 0; at < all.size(); ++at) {
    if (all[at] == end)
      continue;
    SmallVector<Value> from;
    comesFrom(all[at], from);
    all.insert(from.begin(), from.end());
  }
  return all;
}

/// Whether `loop` is known to go round only a few times.
bool isShort(Operation *loop, int64_t least) {
  auto turns = dyn_cast<scf::ForOp>(loop);
  if (!turns)
    return false;
  // (The bounds are whole numbers made an index.)
  auto number = [](Value value) -> std::optional<int64_t> {
    while (auto cast = value.getDefiningOp<arith::IndexCastOp>())
      value = cast.getIn();
    APInt found;
    if (!matchPattern(value, m_ConstantInt(&found)))
      return std::nullopt;
    return found.getSExtValue();
  };
  std::optional<int64_t> from = number(turns.getLowerBound());
  std::optional<int64_t> to = number(turns.getUpperBound());
  std::optional<int64_t> step = number(turns.getStep());
  return from && to && step && *step > 0 && (*to - *from) / *step < least;
}

struct EntTextJoins : public mlir::ent::impl::EntTextJoinsBase<EntTextJoins> {
  using EntTextJoinsBase::EntTextJoinsBase;

  llvm::DenseSet<Location> said;

  /// A var's text that `loop` begins with as `start`, carries as `carried`
  /// and gives on as `next`: the joins that add to it, where they copy it.
  void carriedText(Operation *loop, Value start, BlockArgument carried,
                   Value next) {
    llvm::SetVector<Value> all = allFrom(next, carried);
    if (!all.contains(carried) || isShort(loop, least))
      return;
    // (Begun anew at some turns, a word that is put together, say: short.)
    if (llvm::any_of(all, [](Value value) {
          return isa_and_nonnull<TextConstantOp>(value.getDefiningOp());
        }))
      return;
    for (Value value : all) {
      auto join = value.getDefiningOp<TextJoinOp>();
      if (!join || !loop->isProperAncestor(join) ||
          !allFrom(join.getLhs(), carried).contains(carried))
        continue;
      TextAppends appends;
      if (appends.flows(join.getLhs(), join))
        continue;
      // (Not where only a fn that looks into it is in the way, `find`, say:
      // the program cannot do without.)
      TextAppends lenient;
      lenient.lookersRead = true;
      if (lenient.flows(join.getLhs(), join))
        continue;
      if (!said.insert(join.getLoc()).second)
        continue;
      TextAppends begins;
      begins.lookersRead = true;
      if (!begins.flows(start, loop)) {
        join.emitRemark("copies the whole text at every turn of the loop, "
                        "and the copies stay until the schedule is done: it "
                        "began as a text that something else may have; begin "
                        "with \"\" and add that text to it");
        continue;
      }
      InFlightDiagnostic remark =
          join.emitRemark("copies the whole text at every turn of the loop, "
                          "and the copies stay until the schedule is done: "
                          "something else may still have the old text; a text "
                          "that only its var has grows where it is");
      // (What carries it on has no place of its own in the program.)
      Operation *other = appends.inTheWay;
      if (other && !isa<scf::YieldOp, scf::ConditionOp, scf::ForOp,
                        scf::WhileOp, scf::IfOp>(other) &&
          other->getLoc() != join.getLoc())
        remark.attachNote(other->getLoc()) << "this may still have it";
    }
  }

  /// A text a field is given, `own`: `reads` finds the reads of that field,
  /// `writes` whether an op gives it a text. Within `within` only.
  void fieldText(Operation *write, Value own,
                 function_ref<bool(Operation *)> reads,
                 function_ref<bool(Operation *, Value &)> writes,
                 Operation *within) {
    auto adds = [&](Value given) -> TextJoinOp {
      TextJoinOp join;
      bool read = false;
      for (Value value : allFrom(given)) {
        if (auto one = value.getDefiningOp<TextJoinOp>(); one && !join)
          join = one;
        read |= value.getDefiningOp() && reads(value.getDefiningOp());
      }
      return read ? join : TextJoinOp();
    };
    TextJoinOp join = adds(own);
    if (!join)
      return;
    for (Operation *loop = write->getParentOp(); loop && loop != within;
         loop = loop->getParentOp()) {
      if (!isa<scf::ForOp, scf::WhileOp>(loop) || isShort(loop, least))
        continue;
      // (Not where the loop gives it another text too: begun anew.)
      bool anew = false;
      loop->walk([&](Operation *op) {
        Value given;
        anew |= writes(op, given) && !adds(given);
      });
      if (anew || !said.insert(join.getLoc()).second)
        return;
      join.emitRemark("copies the whole text at every turn of the loop: a "
                      "field keeps no room for more; add to a var, and give "
                      "the field its text after the loop");
      return;
    }
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    module.walk([&](Operation *op) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        for (auto [start, carried, next] :
             llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                       loop.getYieldedValues()))
          if (isa<StringType>(carried.getType()))
            carriedText(loop, start, carried, next);
      } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
        for (auto [start, carried, next] :
             llvm::zip(loop.getInits(), loop.getBeforeArguments(),
                       loop.getYieldOp().getOperands()))
          if (isa<StringType>(carried.getType()))
            carriedText(loop, start, carried, next);
      } else if (auto write = dyn_cast<WriteOp>(op)) {
        if (!isa<StringType>(write.getValue().getType()))
          return;
        fieldText(
            write, write.getValue(),
            [&](Operation *other) {
              auto read = dyn_cast<ReadOp>(other);
              return read && read.getResourceAttr() == write.getResourceAttr() &&
                     read.getField() == write.getField();
            },
            [&](Operation *other, Value &given) {
              auto also = dyn_cast<WriteOp>(other);
              if (!also || also.getResourceAttr() != write.getResourceAttr() ||
                  also.getField() != write.getField())
                return false;
              given = also.getValue();
              return true;
            },
            nullptr);
      } else if (auto set = dyn_cast<SetOp>(op)) {
        if (!isa<StringType>(set.getValue().getType()))
          return;
        // (A loop in the `for`: at each turn of the `for` the field is
        // another entity's.)
        fieldText(
            set, set.getValue(),
            [&](Operation *other) {
              auto get = dyn_cast<GetOp>(other);
              return get && get.getRef() == set.getRef() &&
                     get.getField() == set.getField();
            },
            [&](Operation *other, Value &given) {
              auto also = dyn_cast<SetOp>(other);
              if (!also || also.getRef() != set.getRef() ||
                  also.getField() != set.getField())
                return false;
              given = also.getValue();
              return true;
            },
            set.getRef().getParentRegion()->getParentOp());
      }
    });
  }
};

} // namespace
