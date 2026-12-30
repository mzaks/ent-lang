//===- TextAppends.h - Which joined texts grow where they are ---*- C++ -*-===//
//
// Asked by the lowering, which makes such joins add to their text
// (LowerToLoops.cpp), and by the remark at those in a loop that copy it at
// every turn (TextJoins.cpp).
//
//===----------------------------------------------------------------------===//

#ifndef ENT_LIB_TRANSFORMS_TEXTAPPENDS_H
#define ENT_LIB_TRANSFORMS_TEXTAPPENDS_H

#include "Ent/EntOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::ent {

/// Which joins may add to their first text where it is
/// (`ent_text_append`): those where nothing has that text any more once
/// it is joined to, so that it may grow, or be given back where it is
/// copied to grow. That is the old value of a var that is added to,
/// `out = out + piece`, in a loop or not: a value that this join is the
/// only one to take, others only reading it before (its length, a byte,
/// a comparison, a copy) or in the other branch of an `if`; and one that
/// was made by joining (or is a text written out), or that a loop or an
/// `if` carries from such values, each of them taken by that edge alone,
/// once each time it is made (not from outside a loop it is in). Not a
/// text a fn is given or one a call gives back, which another may have.
struct TextAppends {
  /// The values whose ownership is being looked at: assumed owned, as
  /// what a loop carries from one turn to the next is.
  DenseSet<Value> visiting;

  /// Whether a fn that gives no text back counts as one that only reads
  /// those it is given. The lowering does not (yet) say so; the remark
  /// asks with it, as a program has no way around such a call.
  bool lookersRead = false;

  bool reads(Operation *op) const {
    if (auto invoke = dyn_cast<InvokeOp>(op))
      return lookersRead && !invoke.getProc() &&
             llvm::none_of(invoke.getResultTypes(),
                           [](Type type) { return isa<StringType>(type); });
    return isa<TextLengthOp, TextAtOp, TextEqualOp, TextHashOp, TextOwnOp,
               TextKeepOp, TextCutOp, TextJoinOp>(op);
  }

  /// Whether `use` is done before `consumer` runs: before it in its
  /// block, or before an op that `consumer` is in.
  static bool before(Operation *use, Operation *consumer) {
    for (Operation *op = consumer; op && op->getBlock();
         op = op->getParentOp())
      if (Operation *at = op->getBlock()->findAncestorOpInBlock(*use))
        return at != op && at->isBeforeInBlock(op);
    return false;
  }

  /// Whether `use` and `consumer` are in the two branches of one `if`.
  static bool exclusive(Operation *use, Operation *consumer) {
    for (Operation *parent = consumer->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto branch = dyn_cast<scf::IfOp>(parent);
      if (!branch || branch.getElseRegion().empty())
        continue;
      bool consumerThen =
          branch.getThenRegion().isAncestor(consumer->getParentRegion());
      Region &other =
          consumerThen ? branch.getElseRegion() : branch.getThenRegion();
      if (other.isAncestor(use->getParentRegion()))
        return true;
    }
    return false;
  }

  /// Whether `value`'s other uses only read it.
  bool onlyRead(Value value, Operation *passedBack) const {
    return llvm::all_of(value.getUses(), [&](OpOperand &use) {
      return reads(use.getOwner()) || use.getOwner() == passedBack;
    });
  }

  /// Whether a loop that takes the text as its operand `operand` (a var
  /// it carries) only reads it and passes it on as it is, and gives it
  /// to nothing after: as a read.
  bool passesThrough(Operation *loop, unsigned operand) const {
    if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
      unsigned first = forOp.getNumControlOperands();
      if (operand < first)
        return false;
      unsigned i = operand - first;
      auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      BlockArgument carried = forOp.getRegionIterArg(i);
      return yield.getOperand(i) == carried && onlyRead(carried, yield) &&
             forOp.getResult(i).use_empty();
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(loop)) {
      BlockArgument before = whileOp.getBeforeArguments()[operand];
      scf::ConditionOp condition = whileOp.getConditionOp();
      // (Passed to the after region and to the results at one place.)
      std::optional<unsigned> at;
      for (auto [j, arg] : llvm::enumerate(condition.getArgs()))
        if (arg == before) {
          if (at)
            return false;
          at = j;
        }
      if (!at || !onlyRead(before, condition) ||
          !whileOp.getResult(*at).use_empty())
        return false;
      BlockArgument after = whileOp.getAfterArguments()[*at];
      scf::YieldOp yield = whileOp.getYieldOp();
      return yield.getOperand(operand) == after && onlyRead(after, yield);
    }
    return false;
  }

  /// What was found to be in the way, first: another that has the text
  /// (for a remark).
  Operation *inTheWay = nullptr;

  /// Whether `consumer` is the only one to take `value`.
  bool sole(Value value, Operation *consumer) {
    unsigned taken = 0;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user == consumer) {
        if (++taken > 1) {
          inTheWay = inTheWay ? inTheWay : user;
          return false;
        }
        continue;
      }
      bool read = reads(user) || passesThrough(user, use.getOperandNumber());
      if (!(read && before(user, consumer)) && !exclusive(user, consumer)) {
        inTheWay = inTheWay ? inTheWay : user;
        return false;
      }
    }
    return taken == 1;
  }

  /// Whether `consumer` runs at most once each time `value` is made: no
  /// loop between them, only `if`s.
  static bool once(Value value, Operation *consumer) {
    Block *home = value.getParentBlock();
    Operation *op = consumer;
    while (op->getBlock() != home) {
      Operation *parent = op->getParentOp();
      if (!parent || !isa<scf::IfOp>(parent))
        return false;
      op = parent;
    }
    return true;
  }

  bool flows(Value value, Operation *consumer) {
    return sole(value, consumer) && once(value, consumer) && owned(value);
  }

  /// Whether nothing else may have the text `value` is.
  bool owned(Value value) {
    if (!visiting.insert(value).second)
      return true;
    bool result = made(value);
    visiting.erase(value);
    return result;
  }

  bool made(Value value) {
    if (Operation *def = value.getDefiningOp()) {
      if (isa<TextJoinOp, TextKeepOp, TextConstantOp>(def))
        return true;
      unsigned i = cast<OpResult>(value).getResultNumber();
      // (What a call gives back of a var's text it was given: its own.)
      if (auto invoke = dyn_cast<InvokeOp>(def)) {
        auto function = SymbolTable::lookupNearestSymbolFrom<FunctionOp>(
            invoke, invoke.getCalleeAttr());
        auto handed = function ? function->getAttrOfType<DenseI32ArrayAttr>(
                                     "ent.handed")
                               : DenseI32ArrayAttr();
        return handed && i >= invoke.getNumResults() - handed.size();
      }
      if (auto call = dyn_cast<func::CallOp>(def)) {
        auto func = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        return func && func.getResultAttr(i, "ent.owned");
      }
      if (auto loop = dyn_cast<scf::ForOp>(def)) {
        auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
        return flows(loop.getInitArgs()[i], loop) &&
               flows(yield.getOperand(i), yield);
      }
      if (auto branch = dyn_cast<scf::IfOp>(def)) {
        if (branch.getElseRegion().empty())
          return false;
        return flows(branch.thenYield().getOperand(i), branch.thenYield()) &&
               flows(branch.elseYield().getOperand(i), branch.elseYield());
      }
      if (auto loop = dyn_cast<scf::WhileOp>(def)) {
        scf::ConditionOp condition = loop.getConditionOp();
        return flows(condition.getArgs()[i], condition);
      }
      return false;
    }
    auto argument = cast<BlockArgument>(value);
    Block *block = argument.getOwner();
    Operation *parent = block->getParentOp();
    unsigned i = argument.getArgNumber();
    // (A var's text a function is given: the caller hands it over.)
    if (auto function = dyn_cast_or_null<FunctionOp>(parent)) {
      auto handed = function->getAttrOfType<DenseI32ArrayAttr>("ent.handed");
      return block->isEntryBlock() && handed &&
             llvm::is_contained(handed.asArrayRef(), (int32_t)i);
    }
    if (auto func = dyn_cast_or_null<func::FuncOp>(parent))
      return block->isEntryBlock() && func.getArgAttr(i, "ent.owned");
    if (auto loop = dyn_cast_or_null<scf::ForOp>(parent)) {
      if (i < 1 || block != loop.getBody())
        return false;
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      return flows(loop.getInitArgs()[i - 1], loop) &&
             flows(yield.getOperand(i - 1), yield);
    }
    if (auto loop = dyn_cast_or_null<scf::WhileOp>(parent)) {
      if (block == loop.getBeforeBody())
        return flows(loop.getInits()[i], loop) &&
               flows(loop.getYieldOp().getOperand(i), loop.getYieldOp());
      scf::ConditionOp condition = loop.getConditionOp();
      return flows(condition.getArgs()[i], condition);
    }
    return false;
  }

  /// How `join` may add to its first text where it is: `ent_text_append`
  /// for a text a loop or an `if` carries (a var that is added to again
  /// and again, given room to grow into), `ent_text_extend` for one that
  /// was joined just before (`x + y + z`: only where it is the block cut
  /// last, else copied as a join copies; no room); none for a text
  /// written out, which a join copies as it would.
  /// (A text joined just before by `ent_text_append` grows on as it does:
  /// `out = out + a + b`. Joins are looked at in order, defs first.)
  DenseMap<Operation *, StringRef> how;
  StringRef appends(TextJoinOp join) {
    Value lhs = join.getLhs();
    StringRef result;
    if (!lhs.getDefiningOp<TextConstantOp>() && flows(lhs, join)) {
      auto before = lhs.getDefiningOp<TextJoinOp>();
      result = before && how.lookup(before) != "ent_text_append"
                   ? "ent_text_extend"
                   : "ent_text_append";
    }
    how[join] = result;
    return result;
  }
};

} // namespace mlir::ent

#endif // ENT_LIB_TRANSFORMS_TEXTAPPENDS_H
