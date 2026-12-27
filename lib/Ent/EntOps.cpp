#include "Ent/EntOps.h"
#include "Ent/Structure.h"
#include "Ent/World.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;
using namespace mlir::ent;

// `(@A, optional @B)`, used by ent.archetype.
static ParseResult parseComponentList(OpAsmParser &parser, ArrayAttr &list,
                                      ArrayAttr &optional) {
  SmallVector<Attribute> components, optionals;
  auto parseOne = [&]() -> ParseResult {
    bool isOptional = succeeded(parser.parseOptionalKeyword("optional"));
    FlatSymbolRefAttr symbol;
    if (parser.parseAttribute(symbol))
      return failure();
    components.push_back(symbol);
    if (isOptional)
      optionals.push_back(symbol);
    return success();
  };
  if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren, parseOne))
    return failure();
  list = parser.getBuilder().getArrayAttr(components);
  if (!optionals.empty())
    optional = parser.getBuilder().getArrayAttr(optionals);
  return success();
}

static void printComponentList(OpAsmPrinter &p, Operation *, ArrayAttr list,
                               ArrayAttr optional) {
  p << "(";
  llvm::interleaveComma(list, p, [&](Attribute component) {
    if (optional && llvm::is_contained(optional, component))
      p << "optional ";
    p << component;
  });
  p << ")";
}

// A bare keyword naming how ent.apply combines values: `add`, `min`, `max`.
static ParseResult parseRule(OpAsmParser &parser, StringAttr &rule) {
  StringRef keyword;
  if (parser.parseKeyword(&keyword))
    return failure();
  rule = parser.getBuilder().getStringAttr(keyword);
  return success();
}

static void printRule(OpAsmPrinter &p, Operation *, StringAttr rule) {
  p << rule.getValue();
}

// `f32, i64`: the parameter types of ent.extern, possibly none.
static ParseResult parseParamTypes(OpAsmParser &parser, ArrayAttr &params) {
  SmallVector<Type> types;
  Type type;
  OptionalParseResult first = parser.parseOptionalType(type);
  if (first.has_value()) {
    if (failed(*first))
      return failure();
    types.push_back(type);
    while (succeeded(parser.parseOptionalComma())) {
      if (parser.parseType(type))
        return failure();
      types.push_back(type);
    }
  }
  params = parser.getBuilder().getTypeArrayAttr(types);
  return success();
}

static void printParamTypes(OpAsmPrinter &p, Operation *, ArrayAttr params) {
  llvm::interleaveComma(params.getAsValueRange<TypeAttr>(), p);
}

#define GET_OP_CLASSES
#include "Ent/EntOps.cpp.inc"

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

/// Parse `(%a: T, %b: U) attr-dict-with-keyword? {region}` where the
/// arguments become the region's entry block arguments. `beforeRegion`
/// parses anything that sits between the argument list and the region.
template <typename OpTy>
static ParseResult
parseArgsAndBody(OpAsmParser &parser, OperationState &result,
                 function_ref<ParseResult()> beforeRegion = nullptr) {
  SmallVector<OpAsmParser::Argument> args;
  if (parser.parseArgumentList(args, OpAsmParser::Delimiter::Paren,
                               /*allowType=*/true))
    return failure();
  if (beforeRegion && beforeRegion())
    return failure();
  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();
  Region *body = result.addRegion();
  if (parser.parseRegion(*body, args))
    return failure();
  OpTy::ensureTerminator(*body, parser.getBuilder(), result.location);
  return success();
}

static void printArgs(OpAsmPrinter &p, Region &body) {
  p << "(";
  llvm::interleaveComma(body.getArguments(), p,
                        [&](BlockArgument arg) { p.printRegionArgument(arg); });
  p << ")";
}

static void printBody(OpAsmPrinter &p, Region &body) {
  p << " ";
  p.printRegion(body, /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/false);
}

/// Refs may only be introduced by `ent.query`; a system or schedule taking a
/// ref parameter would smuggle component access past the declared sets.
static LogicalResult verifyNoRefParams(Operation *op, Region &body) {
  for (BlockArgument arg : body.getArguments())
    if (isa<RefType>(arg.getType()))
      return op->emitOpError("parameter #")
             << arg.getArgNumber()
             << " is a component reference; references can only be bound "
                "by 'ent.query'";
  return success();
}

static ComponentOp lookupComponent(SymbolTableCollection &symbolTable,
                                   Operation *from, FlatSymbolRefAttr ref) {
  return symbolTable.lookupNearestSymbolFrom<ComponentOp>(from, ref);
}

/// Resolve the field that a get/set names and return its declared type.
static FailureOr<Type> resolveField(SymbolTableCollection &symbolTable,
                                    Operation *op, RefType refType,
                                    StringRef field) {
  // A ref names a component (bound by a query) or a relation (bound by
  // ent.edges).
  if (auto relation = symbolTable.lookupNearestSymbolFrom<RelationOp>(
          op, refType.getComponent())) {
    Type fieldType = relation.getFieldType(field);
    if (!fieldType)
      return op->emitOpError("relation ")
             << refType.getComponent() << " has no field '" << field << "'";
    return fieldType;
  }
  ComponentOp component =
      lookupComponent(symbolTable, op, refType.getComponent());
  if (!component)
    return op->emitOpError("references unknown component ")
           << refType.getComponent();
  Type fieldType = component.getFieldType(field);
  if (!fieldType)
    return op->emitOpError("component ")
           << refType.getComponent() << " has no field '" << field << "'";
  return fieldType;
}

//===----------------------------------------------------------------------===//
// ComponentOp and ResourceOp
//===----------------------------------------------------------------------===//

// @Name (field: type, ...)
template <typename OpTy>
static ParseResult parseRecord(OpAsmParser &parser, OperationState &result) {
  StringAttr name;
  if (parser.parseSymbolName(name, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();

  SmallVector<Attribute> names, types;
  auto parseField = [&]() -> ParseResult {
    std::string field;
    Type type;
    if (parser.parseKeywordOrString(&field) || parser.parseColon() ||
        parser.parseType(type))
      return failure();
    names.push_back(parser.getBuilder().getStringAttr(field));
    types.push_back(TypeAttr::get(type));
    return success();
  };
  if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Paren,
                                     parseField))
    return failure();

  Builder &b = parser.getBuilder();
  result.addAttribute(OpTy::getFieldNamesAttrName(result.name),
                      b.getArrayAttr(names));
  result.addAttribute(OpTy::getFieldTypesAttrName(result.name),
                      b.getArrayAttr(types));
  // `[from @C] [to @D] [tree] capacity N`, for relations.
  if constexpr (std::is_same_v<OpTy, RelationOp>) {
    for (StringRef end : {"from", "to"}) {
      if (failed(parser.parseOptionalKeyword(end)))
        continue;
      FlatSymbolRefAttr component;
      if (parser.parseAttribute(component))
        return failure();
      result.addAttribute(end, component);
    }
    if (succeeded(parser.parseOptionalKeyword("tree")))
      result.addAttribute(OpTy::getTreeAttrName(result.name),
                          b.getUnitAttr());
    if (succeeded(parser.parseOptionalKeyword("sorted")))
      result.addAttribute(OpTy::getSortedAttrName(result.name),
                          b.getUnitAttr());
    if (succeeded(parser.parseOptionalKeyword("ordered"))) {
      FlatSymbolRefAttr component;
      std::string field;
      if (parser.parseKeyword("by") || parser.parseAttribute(component) ||
          parser.parseString(&field))
        return failure();
      result.addAttribute(OpTy::getOrderComponentAttrName(result.name),
                          component);
      result.addAttribute(OpTy::getOrderFieldAttrName(result.name),
                          b.getStringAttr(field));
    }
    int64_t capacity;
    if (parser.parseKeyword("capacity") || parser.parseInteger(capacity))
      return failure();
    result.addAttribute(OpTy::getCapacityAttrName(result.name),
                        b.getI64IntegerAttr(capacity));
  }
  // `capacity N`, for buffers.
  if constexpr (std::is_same_v<OpTy, BufferOp>) {
    int64_t capacity;
    if (parser.parseKeyword("capacity") || parser.parseInteger(capacity))
      return failure();
    result.addAttribute(OpTy::getCapacityAttrName(result.name),
                        b.getI64IntegerAttr(capacity));
  }
  // `[apart] [capacity N]`, for components.
  if constexpr (std::is_same_v<OpTy, ComponentOp>) {
    if (succeeded(parser.parseOptionalKeyword("apart")))
      result.addAttribute(OpTy::getApartAttrName(result.name),
                          b.getUnitAttr());
    if (succeeded(parser.parseOptionalKeyword("capacity"))) {
      int64_t capacity;
      if (parser.parseInteger(capacity))
        return failure();
      result.addAttribute(OpTy::getCapacityAttrName(result.name),
                          b.getI64IntegerAttr(capacity));
    }
  }
  return parser.parseOptionalAttrDict(result.attributes);
}

template <typename OpTy>
static void printRecord(OpTy op, OpAsmPrinter &p) {
  p << " ";
  p.printSymbolName(op.getSymName());
  p << " (";
  llvm::interleaveComma(
      llvm::zip(op.getFieldNames(), op.getFieldTypes()), p, [&](auto field) {
        p.printKeywordOrString(cast<StringAttr>(std::get<0>(field)).getValue());
        p << ": " << cast<TypeAttr>(std::get<1>(field)).getValue();
      });
  p << ")";
  SmallVector<StringRef, 4> elided{op.getSymNameAttrName(),
                                   op.getFieldNamesAttrName(),
                                   op.getFieldTypesAttrName()};
  if constexpr (std::is_same_v<OpTy, BufferOp>) {
    p << " capacity " << op.getCapacity();
    elided.push_back(op.getCapacityAttrName());
  }
  if constexpr (std::is_same_v<OpTy, ComponentOp>) {
    if (op.getApart())
      p << " apart";
    if (std::optional<int64_t> capacity = op.getCapacity())
      p << " capacity " << *capacity;
    elided.push_back(op.getCapacityAttrName());
    elided.push_back(op.getApartAttrName());
  }
  if constexpr (std::is_same_v<OpTy, RelationOp>) {
    if (FlatSymbolRefAttr from = op.getFromAttr())
      p << " from " << from;
    if (FlatSymbolRefAttr to = op.getToAttr())
      p << " to " << to;
    if (op.getTree())
      p << " tree";
    if (op.getSorted())
      p << " sorted";
    if (op.isOrdered())
      p << " ordered by " << op.getOrderComponentAttr() << " "
        << op.getOrderFieldAttr();
    p << " capacity " << op.getCapacity();
    elided.append({op.getCapacityAttrName(), op.getFromAttrName(),
                   op.getToAttrName(), op.getTreeAttrName(),
                   op.getSortedAttrName(), op.getOrderComponentAttrName(),
                   op.getOrderFieldAttrName()});
  }
  p.printOptionalAttrDict(op->getAttrs(), elided);
}

static LogicalResult verifyRecord(Operation *op, ArrayAttr names,
                                  ArrayAttr types) {
  if (names.size() != types.size())
    return op->emitOpError("has ") << names.size() << " field names but "
                                   << types.size() << " field types";

  llvm::StringSet<> seen;
  for (auto [nameAttr, typeAttr] : llvm::zip(names, types)) {
    StringRef name = cast<StringAttr>(nameAttr).getValue();
    // The empty name stands for an optional component's presence column.
    if (name.empty())
      return op->emitOpError("has a field without a name");
    if (!seen.insert(name).second)
      return op->emitOpError("has duplicate field '") << name << "'";
    // Scalars only for now: layout passes split components into one column
    // per field, which needs every field to be a plain value. An entity id
    // is one too (a relation).
    Type type = cast<TypeAttr>(typeAttr).getValue();
    if (!isa<IntegerType, FloatType, IndexType, EntityType, TextType,
             StringType, EnumType, IndexOfType>(type))
      return op->emitOpError("field '")
             << name << "' has type " << type
             << "; only integer, float, index, entity, text, enum and "
                "row-number fields are supported";
    if (auto text = dyn_cast<TextType>(type))
      if (text.getCapacity() == 0 || text.getCapacity() > TextType::kMaxCapacity)
        return op->emitOpError("field '")
               << name << "' is a text of capacity " << text.getCapacity()
               << "; a text holds 1 to " << TextType::kMaxCapacity
               << " bytes";
  }
  return success();
}

static Type lookupFieldType(ArrayAttr names, ArrayAttr types,
                            StringRef name) {
  for (auto [nameAttr, typeAttr] : llvm::zip(names, types))
    if (cast<StringAttr>(nameAttr).getValue() == name)
      return cast<TypeAttr>(typeAttr).getValue();
  return {};
}

ParseResult ComponentOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseRecord<ComponentOp>(parser, result);
}
void ComponentOp::print(OpAsmPrinter &p) { printRecord(*this, p); }
LogicalResult ComponentOp::verify() {
  return verifyRecord(*this, getFieldNames(), getFieldTypes());
}
Type ComponentOp::getFieldType(StringRef name) {
  return lookupFieldType(getFieldNames(), getFieldTypes(), name);
}

ParseResult BufferOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseRecord<BufferOp>(parser, result);
}
void BufferOp::print(OpAsmPrinter &p) { printRecord(*this, p); }
LogicalResult BufferOp::verify() {
  if (failed(verifyRecord(*this, getFieldNames(), getFieldTypes())))
    return failure();
  if (getFieldNames().empty())
    return emitOpError("has no fields");
  for (auto [name, type] :
       llvm::zip(getFieldNames().getAsValueRange<StringAttr>(),
                 getFieldTypes().getAsValueRange<TypeAttr>()))
    if (!isa<IntegerType, FloatType, EnumType, EntityType, IndexOfType>(type))
      return emitOpError("field '")
             << name << "' has type " << type
             << "; a buffer's fields are numbers, bools, enums, entities "
                "and row numbers";
  return success();
}
Type BufferOp::getFieldType(StringRef name) {
  return lookupFieldType(getFieldNames(), getFieldTypes(), name);
}

/// The buffer `op` names, or an error.
static BufferOp lookupBuffer(SymbolTableCollection &symbolTable, Operation *op,
                             FlatSymbolRefAttr name) {
  auto buffer = symbolTable.lookupNearestSymbolFrom<BufferOp>(op, name);
  if (!buffer)
    op->emitOpError("refers to unknown buffer ") << name;
  return buffer;
}

/// Whether `op` is in a function that was given the entities that have
/// `component` (a parameter of the type of a buffer's, by the component's
/// name), to change them too where `toChange`.
static bool isGiven(Operation *op, FlatSymbolRefAttr component,
                    bool toChange) {
  auto function = op->getParentOfType<FunctionOp>();
  if (!function)
    return false;
  for (Type type : function.getParams().getAsValueRange<TypeAttr>())
    if (auto handed = dyn_cast<BufferType>(type);
        handed && handed.getName() == component &&
        (handed.getMut() || !toChange))
      return true;
  return false;
}

/// Whether `op` is in a query that runs as one query per entity (`turn`):
/// what it does there takes effect at once.
static bool isInTurn(Operation *op) {
  auto query = op->getParentOfType<QueryOp>();
  return query && query.isTurn();
}

LogicalResult AppendOp::verify() {
  // (In a query that goes by a field, the row is there at once: wherever
  // the op stands.)
  if (auto query = (*this)->getParentOfType<QueryOp>();
      query && query.hasBy())
    return success();
  if (auto query = (*this)->getParentOfType<QueryOp>()) {
    if ((*this)->getParentOfType<EdgesOp>())
      return emitOpError("inside 'ent.edges' is not supported yet");
    for (Operation *parent = (*this)->getParentOp(); parent != query;
         parent = parent->getParentOp())
      if (isa<LoopLikeOpInterface>(parent))
        return emitOpError("must not be inside a loop ('")
               << parent->getName()
               << "') in a query: it may run at most once per entity";
  } else if (!(*this)->getParentOfType<SystemOp>() &&
             !(*this)->getParentOfType<FunctionOp>()) {
    return emitOpError("must be inside an 'ent.system'");
  }
  return success();
}

static BufferOp verifyBufferUse(SymbolTableCollection &symbolTable,
                                Operation *op, FlatSymbolRefAttr name,
                                bool writes, bool outside,
                                StringRef what = {});

LogicalResult AppendOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp buffer = verifyBufferUse(symbolTable, *this, getBufferAttr(),
                                    /*writes=*/true, /*outside=*/false,
                                    "appends to ");
  if (!buffer)
    return failure();
  ArrayAttr fieldTypes = buffer.getFieldTypes();
  if (fieldTypes.size() != getValues().size())
    return emitOpError("gives ")
           << getValues().size() << " values, but " << getBufferAttr()
           << " has " << fieldTypes.size() << " fields";
  for (auto [index, value, typeAttr] :
       llvm::enumerate(getValues(), fieldTypes))
    if (value.getType() != cast<TypeAttr>(typeAttr).getValue())
      return emitOpError("value #")
             << index << " has type " << value.getType() << ", but field '"
             << cast<StringAttr>(buffer.getFieldNames()[index]).getValue()
             << "' has type " << cast<TypeAttr>(typeAttr).getValue();
  return success();
}

/// What the ops that read or change a buffer share: the buffer is one,
/// the op is in a system (and, where `outside`, in none of its queries)
/// that may read it, or write it; or in the body of a function that was
/// given the buffer (`mut`, to change it).
static BufferOp verifyBufferUse(SymbolTableCollection &symbolTable,
                                Operation *op, FlatSymbolRefAttr name,
                                bool writes, bool outside, StringRef what) {
  BufferOp buffer = lookupBuffer(symbolTable, op, name);
  if (!buffer)
    return {};
  if (what.empty())
    what = writes ? "empties " : "reads ";
  auto system = op->getParentOfType<SystemOp>();
  if (!system) {
    auto function = op->getParentOfType<FunctionOp>();
    if (!function) {
      op->emitOpError("must be inside an 'ent.system'");
      return {};
    }
    bool given = false, changed = false;
    // (Rows it was given, `!ent.rows`: read and written by their number,
    // or handed on.)
    bool byRows = op->hasAttr(kWindowAttr) || isa<BufferRowsOp>(op);
    for (Type type : function.getParams().getAsValueRange<TypeAttr>()) {
      if (auto handed = dyn_cast<BufferType>(type);
          handed && handed.getName() == name) {
        given = true;
        changed |= handed.getMut();
      }
      if (auto rows = dyn_cast<RowsType>(type);
          rows && byRows && rows.getName() == name) {
        given = true;
        changed |= rows.getMut();
      }
    }
    if (!given || (writes && !changed)) {
      op->emitOpError(what)
          << name << " but function @" << function.getSymName()
          << (given ? " is given it to read: it has no parameter of type "
                      "'!ent.buffer<"
                    : " is not given it: it has no parameter of type "
                      "'!ent.buffer<")
          << name << (given ? ", mut>'" : ">'");
      return {};
    }
    return buffer;
  }
  if (outside && op->getParentOfType<QueryOp>() && !isInTurn(op)) {
    op->emitOpError("must not be inside a query");
    return {};
  }
  if (writes ? !system.canWrite(name) : !system.canRead(name)) {
    op->emitOpError(what)
        << name << " but system @" << system.getSymName()
        << " does not declare it in " << (writes ? "'writes'" : "'reads'");
    return {};
  }
  return buffer;
}

LogicalResult ClusterOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto index =
      symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, getIndexAttr());
  auto info = index ? index->getAttrOfType<DictionaryAttr>("ent.index")
                    : DictionaryAttr();
  if (!info || !info.get("clustered"))
    return emitOpError("names ")
           << getIndexAttr() << ", which is no clustered index";
  if ((*this)->getParentOfType<QueryOp>())
    return emitOpError("is in a 'for': rows move between systems");
  return success();
}

LogicalResult KdTreeOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto index =
      symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, getIndexAttr());
  if (!index || !index->getAttrOfType<DictionaryAttr>("ent.index"))
    return emitOpError("names ") << getIndexAttr() << ", which is no index";
  if (!symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, getCellsAttr()))
    return emitOpError("names ") << getCellsAttr() << ", which is no buffer";
  if (getAtAttr()) {
    auto at = symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, getAtAttr());
    if (!at)
      return emitOpError("names ") << getAtAttr() << ", which is no buffer";
    auto fields = at.getFieldNames();
    if (fields.size() != 1 || cast<StringAttr>(fields[0]).getValue() != "row" ||
        !cast<TypeAttr>(at.getFieldTypes()[0]).getValue().isInteger(32))
      return emitOpError("is told where rows went in ")
             << getAtAttr() << ", which has more than a 'row' of i32";
  }
  if (getPositions().size() < 2 || getPositions().size() > 3)
    return emitOpError("is of two places or of three");
  if (getLeaf() < 1)
    return emitOpError("has leaves of no rows");
  if ((*this)->getParentOfType<QueryOp>())
    return emitOpError("is in a 'for': it is made between them");
  return success();
}

/// What marks a buffer a set (WorldLayout::kSetAttr).
static constexpr StringLiteral kSetMark = "ent.set";

/// A set (a buffer marked ent.set) that `op` reads or changes; null, said,
/// where `name` is none.
static BufferOp verifySetUse(SymbolTableCollection &symbolTable, Operation *op,
                             FlatSymbolRefAttr name, bool writes,
                             StringRef what) {
  BufferOp set = verifyBufferUse(symbolTable, op, name, writes,
                                 /*outside=*/false, what);
  if (!set)
    return {};
  if (!set->hasAttr(kSetMark)) {
    op->emitOpError("asks for a set, and ") << name << " is a buffer";
    return {};
  }
  if (!op->getParentOfType<SystemOp>()) {
    op->emitOpError("must be inside an 'ent.system': a set is a system's");
    return {};
  }
  return set;
}

LogicalResult
BufferCopyOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp target =
      verifyBufferUse(symbolTable, *this, getBufferAttr(),
                      /*writes=*/true, /*outside=*/true, "gives rows to ");
  BufferOp source = verifyBufferUse(symbolTable, *this, getFromAttr(),
                                    /*writes=*/false, /*outside=*/true);
  if (!target || !source)
    return failure();
  if (target->hasAttr(kSetMark) != source->hasAttr(kSetMark))
    return emitOpError("copies between a set and a buffer");
  if (target.getFieldTypes() != source.getFieldTypes())
    return emitOpError("copies the rows of ")
           << getFromAttr() << ", whose fields are not those of "
           << getBufferAttr();
  return success();
}

/// What makes a set a family of sets: how many (an index's, see
/// WorldLayout::kSetPartsAttr).
static constexpr StringLiteral kSetPartsMark = "ent.set_parts";

LogicalResult SetAddOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp set = verifySetUse(symbolTable, *this, getBufferAttr(),
                              /*writes=*/true,
                              getRemove() ? "takes an entity out of "
                                          : "puts an entity into ");
  if (!set)
    return failure();
  if (set->hasAttr(kSetPartsMark) != bool(getPart()))
    return emitOpError(getPart() ? "names a set of a family, and "
                                 : "names no set of the family ")
           << getBufferAttr() << (getPart() ? " is one set" : "");
  return success();
}

LogicalResult SetCountOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp set = verifySetUse(symbolTable, *this, getBufferAttr(),
                              /*writes=*/false, "counts ");
  if (!set)
    return failure();
  if (!set->hasAttr(kSetPartsMark))
    return emitOpError("counts a set of a family, and ")
           << getBufferAttr() << " is one set";
  return success();
}

LogicalResult SetHasOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp set = verifySetUse(symbolTable, *this, getBufferAttr(),
                              /*writes=*/false, "reads ");
  if (!set)
    return failure();
  if (set->hasAttr(kSetPartsMark))
    return emitOpError("reads a family of sets, ")
           << getBufferAttr() << ", as one";
  return success();
}

LogicalResult SetAddOp::verify() {
  // In a query that does not take turns its entities run in any order,
  // and on many threads: what one puts into the set another must not see,
  // nor take out.
  auto query = (*this)->getParentOfType<QueryOp>();
  if (!query || query.isTurn())
    return success();
  if (query.getInSet() == getBufferAttr())
    return emitOpError("changes the set its query visits the entities of");
  Operation *other = nullptr;
  query.getBody().walk([&](Operation *op) {
    if (other)
      return;
    if (auto add = dyn_cast<SetAddOp>(op))
      if (add.getBufferAttr() == getBufferAttr() &&
          add.getRemove() != getRemove())
        other = op;
    if (isa<SetHasOp, BufferLenOp>(op) &&
        cast<FlatSymbolRefAttr>(op->getAttr("buffer")) == getBufferAttr())
      other = op;
  });
  if (!other)
    return success();
  InFlightDiagnostic diag =
      emitOpError("changes ")
      << getBufferAttr()
      << (isa<SetAddOp>(other)
              ? ", which its query also changes the other way: what it "
                "holds after would depend on the order"
              : ", which its query also reads: what an entity finds would "
                "depend on the order");
  diag.attachNote(other->getLoc()) << "here";
  return diag;
}

LogicalResult ClearOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  return verifyBufferUse(symbolTable, *this, getBufferAttr(), /*writes=*/true,
                         /*outside=*/true)
             ? success()
             : failure();
}

LogicalResult
BufferLenOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  return verifyBufferUse(symbolTable, *this, getBufferAttr(),
                         /*writes=*/false, /*outside=*/false)
             ? success()
             : failure();
}

LogicalResult
BufferAtOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp buffer = verifyBufferUse(symbolTable, *this, getBufferAttr(),
                                    /*writes=*/false, /*outside=*/false);
  if (!buffer)
    return failure();
  Type type = buffer.getFieldType(getField());
  if (!type)
    return emitOpError("reads '")
           << getField() << "', which " << getBufferAttr() << " has not";
  if (type != getResult().getType())
    return emitOpError("gives ")
           << getResult().getType() << ", but the field is " << type;
  if (auto index = dyn_cast<IndexOfType>(getIndex().getType());
      index && index.getBuffer() != getBufferAttr())
    return emitOpError("reads ") << getBufferAttr() << " by a row number of "
                                 << index.getBuffer();
  return success();
}

LogicalResult IndexGetOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto buffer =
      symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, getBufferAttr());
  auto info = buffer ? buffer->getAttrOfType<DictionaryAttr>("ent.index")
                     : DictionaryAttr();
  if (!info || !info.get("hash"))
    return emitOpError("asks ") << getBufferAttr() << ", not a hash index";
  for (StringRef part : {"_list", "_tags"})
    if (!symbolTable.lookupNearestSymbolFrom<BufferOp>(
            *this,
            StringAttr::get(getContext(), getBufferAttr().getValue() + part)))
      return emitOpError("asks ")
             << getBufferAttr() << ", which has no '" << part << "'";
  return success();
}

LogicalResult IndexGetOp::verify() {
  if (auto system = (*this)->getParentOfType<SystemOp>();
      system && system.getGpu())
    return emitOpError("is in a 'gpu' system: a hash index is asked on the "
                       "CPU");
  return success();
}

/// `value` through what only changes its type: a row number made of an
/// integer and back, an integer made wider, an index.
static Value throughCasts(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    StringRef name = def->getName().getStringRef();
    if (def->getNumOperands() != 1 ||
        (name != "builtin.unrealized_conversion_cast" &&
         name != "arith.extsi" && name != "arith.extui" &&
         name != "arith.index_cast" && name != "arith.index_castui"))
      break;
    value = def->getOperand(0);
  }
  return value;
}

/// Whether `value` is the same for every entity of `query`: made outside
/// it, or in it of constants, uniques, buffers and calls of fns with such
/// values only.
static bool sameForAll(Value value, QueryOp query, unsigned depth = 0) {
  Operation *def = value.getDefiningOp();
  if (!def)
    return !query->isAncestor(value.getParentBlock()->getParentOp());
  if (!query->isProperAncestor(def))
    return true;
  if (depth > 32 || def->getNumRegions() != 0 || def->getNumResults() != 1)
    return false;
  if (!isa<ReadOp, BufferAtOp, BufferLenOp, BufferOfOp, InvokeOp>(def) &&
      !isPure(def))
    return false;
  if (auto invoke = dyn_cast<InvokeOp>(def); invoke && invoke.getProc())
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return sameForAll(operand, query, depth + 1);
  });
}

bool mlir::ent::sameValue(Value a, Value b) {
  if (a == b)
    return true;
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  if (!x || !y || x->getName() != y->getName() ||
      x->getAttrDictionary() != y->getAttrDictionary() ||
      x->getNumOperands() != y->getNumOperands() ||
      x->getNumRegions() != 0 || y->getNumRegions() != 0 ||
      x->getResultTypes() != y->getResultTypes())
    return false;
  for (auto [p, q] : llvm::zip(x->getOperands(), y->getOperands()))
    if (!sameValue(p, q))
      return false;
  return true;
}

FailureOr<OwnRow> mlir::ent::ownRowOf(BufferSetOp set, std::string &why) {
  auto query = set->getParentOfType<QueryOp>();
  OwnRow row;
  SmallVector<Value> own;
  // The index as terms added (or taken away), through what only changes
  // its type.
  std::function<void(Value, bool)> terms = [&](Value value, bool away) {
    value = throughCasts(value);
    Operation *def = value.getDefiningOp();
    StringRef name = def ? def->getName().getStringRef() : StringRef();
    if (name == "arith.addi" || name == "arith.subi") {
      terms(def->getOperand(0), away);
      terms(def->getOperand(1), name == "arith.subi" ? !away : away);
      return;
    }
    if (sameForAll(value, query)) {
      row.base.push_back({value, away});
      return;
    }
    if (away) {
      own.push_back(Value());
      return;
    }
    own.push_back(value);
  };
  terms(set.getIndex(), false);
  for (Value term : own) {
    if (!term) {
      why = "it takes away what is not the same for every entity";
      return failure();
    }
    if (auto running = term.getDefiningOp<RunningOp>();
        running && !row.running && running.getRule() == "add") {
      row.running = running;
      continue;
    }
    if (row.offset) {
      why = "it adds more than a running sum and one offset to what is the "
            "same for every entity";
      return failure();
    }
    row.offset = term;
  }
  if (!row.running) {
    why = "no running sum ('let row = Count.n += 1', 'let first = Count.n "
          "+= k') says which rows are the entity's";
    return failure();
  }
  Value summed = row.running.getValue();
  APInt step;
  bool constant = matchPattern(summed, m_ConstantInt(&step));
  auto type = cast<IntegerType>(summed.getType());
  row.valueShown = type.isUnsigned() || (constant && !step.isNegative());
  if (!row.offset) {
    row.offsetShown = constant && step.sge(1);
    return row;
  }
  // `for i in 0..k`, with k what the running sum adds: the offset is
  // inside the interval.
  Value offset = throughCasts(row.offset);
  if (auto argument = dyn_cast<BlockArgument>(offset))
    if (auto loop = dyn_cast<LoopLikeOpInterface>(
            argument.getOwner()->getParentOp())) {
      std::optional<Value> induction = loop.getSingleInductionVar();
      std::optional<OpFoldResult> lower = loop.getSingleLowerBound();
      std::optional<OpFoldResult> upper = loop.getSingleUpperBound();
      std::optional<OpFoldResult> by = loop.getSingleStep();
      auto constantOf = [](std::optional<OpFoldResult> bound)
          -> std::optional<APInt> {
        if (!bound)
          return std::nullopt;
        APInt number;
        if (auto value = dyn_cast<Value>(*bound);
            value && matchPattern(value, m_ConstantInt(&number)))
          return number;
        if (auto attr = dyn_cast<Attribute>(*bound))
          if (auto integer = dyn_cast<IntegerAttr>(attr))
            return integer.getValue();
        return std::nullopt;
      };
      std::optional<APInt> from = constantOf(lower), stride = constantOf(by);
      auto upperValue = upper ? dyn_cast<Value>(*upper) : Value();
      row.offsetShown = induction && *induction == argument && from &&
                        !from->isNegative() && stride && stride->sge(1) &&
                        upperValue &&
                        throughCasts(upperValue) == throughCasts(summed);
    }
  return row;
}

LogicalResult
BufferSetOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp buffer = verifyBufferUse(symbolTable, *this, getBufferAttr(),
                                    /*writes=*/true, /*outside=*/false,
                                    "changes ");
  if (!buffer)
    return failure();
  // In a query (not one whose entities take turns): written where it
  // stands, each row by one entity of the query (two that write one row
  // stop the program, see lowerBuffers), which reads nothing else of the
  // buffer: what it read would depend on which entities wrote before.
  // (A row of a window the entity took: its own, see BufferClaimOp.)
  if (auto query = (*this)->getParentOfType<QueryOp>();
      query && !isInTurn(*this) && (*this)->hasAttr(kWindowAttr)) {
    bool claimed = false;
    query.walk([&](BufferClaimOp claim) {
      claimed |= claim.getBufferAttr() == getBufferAttr();
    });
    if (!claimed)
      return emitOpError("writes a row of a window of ")
             << getBufferAttr() << " its query did not take";
  } else if (auto query = (*this)->getParentOfType<QueryOp>();
      query && !isInTurn(*this)) {
    if (query.getCascade() || query.hasBy() ||
        query->hasAttr(QueryOp::kTriggersAttr))
      return emitOpError("writes a row of ")
             << getBufferAttr()
             << " in a query that goes along a tree, by a field or reacts "
                "to changes: not yet";
    if ((*this)->getParentOfType<EachOp>())
      return emitOpError("writes a row of ")
             << getBufferAttr() << " in a 'for' inside a 'for': not yet";
    Operation *reader = nullptr;
    query.walk([&](Operation *op) {
      if (reader || !isa<BufferAtOp, BufferOfOp, AppendOp, BufferFillOp,
                         BufferKeepOp, ClearOp, BufferRowsOp>(op))
        return;
      if (cast<FlatSymbolRefAttr>(op->getAttr("buffer")) == getBufferAttr())
        reader = op;
    });
    if (reader) {
      InFlightDiagnostic diag =
          emitOpError("writes a row of ")
          << getBufferAttr()
          << ", which its query also reads or gives rows: in a query a "
             "buffer that is written is not read (but for its length)";
      diag.attachNote(reader->getLoc()) << "it does here";
      return diag;
    }
    // The row is the entity's own: what a running sum gives it.
    std::string why;
    FailureOr<OwnRow> row = ownRowOf(*this, why);
    if (failed(row))
      return emitOpError("writes a row of ")
             << getBufferAttr()
             << " that is not shown to be its entity's own: " << why
             << ". In a 'for' a row is written at a place the same for every "
                "entity plus a running sum ('Order[at + row]' with 'let row = "
                "Count.rows += 1', or 'Index[at + first + i]' with 'let first "
                "= Count.n += k' and 'for i in 0..k')";
    // And every write of the buffer in the query is of the same rows.
    BufferSetOp other;
    query.walk([&](BufferSetOp set) {
      if (other || set == *this || set.getBufferAttr() != getBufferAttr())
        return;
      std::string ignored;
      FailureOr<OwnRow> its = ownRowOf(set, ignored);
      if (failed(its))
        return;
      bool same = its->running == row->running &&
                  its->base.size() == row->base.size();
      for (auto [a, b] : llvm::zip(its->base, row->base))
        same = same && a.second == b.second && sameValue(a.first, b.first);
      if (!same)
        other = set;
    });
    if (other) {
      InFlightDiagnostic diag =
          emitOpError("writes rows of ")
          << getBufferAttr()
          << " by another running sum, or from another place, than a write "
             "of it in the same query: the two could be the same rows";
      diag.attachNote(other.getLoc()) << "the other write";
      return diag;
    }
  }
  Type type = buffer.getFieldType(getField());
  if (!type)
    return emitOpError("sets '")
           << getField() << "', which " << getBufferAttr() << " has not";
  if (type != getValue().getType())
    return emitOpError("gives ")
           << getValue().getType() << ", but the field is " << type;
  if (auto index = dyn_cast<IndexOfType>(getIndex().getType());
      index && index.getBuffer() != getBufferAttr())
    return emitOpError("sets ") << getBufferAttr() << " by a row number of "
                                << index.getBuffer();
  return success();
}

/// Rows of a buffer handed to a function: in a function, those it was
/// given; in a query, its window (taken where they are to be changed);
/// elsewhere in a system all the rows the buffer has.
LogicalResult
BufferRowsOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto type = cast<RowsType>(getResult().getType());
  if (type.getName() != getBufferAttr())
    return emitOpError("gives rows of ")
           << type.getName() << " for " << getBufferAttr();
  if (!verifyBufferUse(symbolTable, *this, getBufferAttr(),
                       /*writes=*/type.getMut(), /*outside=*/false,
                       "hands rows of "))
    return failure();
  auto query = (*this)->getParentOfType<QueryOp>();
  if (query && !isInTurn(*this) && type.getMut()) {
    bool claimed = false;
    query.walk([&](BufferClaimOp claim) {
      claimed |= claim.getBufferAttr() == getBufferAttr();
    });
    if (!claimed)
      return emitOpError("hands rows of ")
             << getBufferAttr()
             << " to change in a query without a window of it taken";
  }
  return success();
}

/// A window of a buffer in a query: rows the visited entity takes as its
/// own for the run (`w: mut Cohorts[start, count]`), read and written
/// through `ent.buffer.at` and `ent.buffer.set` marked as the window's,
/// and nothing else of the buffer in the query.
LogicalResult
BufferClaimOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!verifyBufferUse(symbolTable, *this, getBufferAttr(), /*writes=*/true,
                       /*outside=*/false, "takes rows of "))
    return failure();
  auto query = (*this)->getParentOfType<QueryOp>();
  if (!query || isInTurn(*this))
    return emitOpError("takes rows of ")
           << getBufferAttr()
           << " outside a query whose entities run at once: a window is "
              "a binding of a 'for' over entities";
  // (A 'for' inside a 'for' reads its entities: what is to change is sent.)
  if ((*this)->getParentOfType<EachOp>() ||
      (*this)->getParentOfType<EdgesOp>())
    return emitOpError("takes rows of ")
           << getBufferAttr()
           << " in a 'for' inside a 'for', which reads its entities";
  // (Read by its name too, where the window is a binding of a query whose
  // entities run at once, in no order (not along a tree, by a field, nor
  // as events come), so taken before any entity's body runs: the rows as
  // they were before the query, those taken read as they were kept; see
  // lowerQuery. Along a tree or by a field each entity's rows are its
  // own, taken where it gets to them.)
  bool binding = (*this)->getBlock() == &query.getBody().front() &&
                 !query.getCascade() && !query.hasBy() &&
                 !query->hasAttr(QueryOp::kTriggersAttr);
  Operation *other = nullptr;
  query.walk([&](Operation *op) {
    if (other || op == getOperation())
      return;
    auto name = op->getAttrOfType<FlatSymbolRefAttr>("buffer");
    if (!name || name != getBufferAttr())
      return;
    bool windowed = isa<BufferAtOp, BufferSetOp>(op) && op->hasAttr(kWindowAttr);
    bool read = binding && isa<BufferAtOp>(op);
    if (!windowed && !read && !isa<BufferLenOp, RowsCheckOp, BufferRowsOp>(op))
      other = op;
  });
  if (other) {
    InFlightDiagnostic diag =
        emitOpError("takes rows of ")
        << getBufferAttr()
        << ", which its query also uses outside the window: in a query a "
           "buffer with a window is written through it (and read through it, "
           "or by its name, and its length read)";
    diag.attachNote(other->getLoc()) << "it does here";
    return diag;
  }
  return success();
}

LogicalResult
BufferKeepOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  return verifyBufferUse(symbolTable, *this, getBufferAttr(), /*writes=*/true,
                         /*outside=*/true, "shortens ")
             ? success()
             : failure();
}

LogicalResult
BufferFillOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  BufferOp buffer = verifyBufferUse(symbolTable, *this, getBufferAttr(),
                                    /*writes=*/true, /*outside=*/true,
                                    "fills ");
  if (!buffer)
    return failure();
  ArrayAttr fieldTypes = buffer.getFieldTypes();
  if (fieldTypes.size() != getValues().size())
    return emitOpError("gives ")
           << getValues().size() << " values, but " << getBufferAttr()
           << " has " << fieldTypes.size() << " fields";
  for (auto [index, value, typeAttr] :
       llvm::enumerate(getValues(), fieldTypes))
    if (value.getType() != cast<TypeAttr>(typeAttr).getValue())
      return emitOpError("value #")
             << index << " has type " << value.getType() << ", but the field "
             << "has type " << cast<TypeAttr>(typeAttr).getValue();
  return success();
}

LogicalResult
BufferOfOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  bool changed = getResult().getType().getMut();
  // The entities that have a component, for a function of the program:
  // outside a query, or in one whose entities take turns.
  if (lookupComponent(symbolTable, *this, getBufferAttr())) {
    for (Operation *user : getResult().getUsers()) {
      auto invoke = dyn_cast<InvokeOp>(user);
      auto function =
          invoke ? symbolTable.lookupNearestSymbolFrom<FunctionOp>(
                       invoke, invoke.getCalleeAttr())
                 : FunctionOp();
      if (!function || !function.isDefined())
        return emitOpError("gives the entities of a component to a "
                           "function of the program, and to nothing else");
    }
    auto query = (*this)->getParentOfType<QueryOp>();
    if (query && !query.isTurn())
      return emitOpError("gives the entities of a component in a query "
                         "whose entities do not take turns: what is read "
                         "of them would depend on the order");
    if (auto system = (*this)->getParentOfType<SystemOp>();
        system && (changed ? !system.canWrite(getBufferAttr())
                           : !system.canRead(getBufferAttr())))
      return emitOpError("gives ")
             << getBufferAttr() << " but system @" << system.getSymName()
             << " does not declare it in "
             << (changed ? "'writes'" : "'reads'");
    return success();
  }
  // (One with a body may be given it in a query, to read.)
  bool inC = changed;
  for (Operation *user : getResult().getUsers()) {
    auto invoke = dyn_cast<InvokeOp>(user);
    if (!invoke || invoke->getParentOp() != (*this)->getParentOp())
      return emitOpError("is for an 'ent.invoke' next to it: a buffer is "
                         "handed to a function, and not kept");
    auto function = symbolTable.lookupNearestSymbolFrom<FunctionOp>(
        invoke, invoke.getCalleeAttr());
    inC |= function && !function.isDefined();
  }
  if (!verifyBufferUse(symbolTable, *this, getBufferAttr(), changed,
                       /*outside=*/inC, changed ? "hands over " : "reads "))
    return failure();
  if (getResult().getType().getName() != getBufferAttr())
    return emitOpError("gives ")
           << getResult().getType() << ", which is not " << getBufferAttr();
  return success();
}

ParseResult ResourceOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseRecord<ResourceOp>(parser, result);
}
void ResourceOp::print(OpAsmPrinter &p) { printRecord(*this, p); }
LogicalResult ResourceOp::verify() {
  if (failed(verifyRecord(*this, getFieldNames(), getFieldTypes())))
    return failure();
  Attribute given = (*this)->getAttr(WorldLayout::kDefaultsAttr);
  if (!given)
    return success();
  auto defaults = dyn_cast<ArrayAttr>(given);
  if (!defaults || defaults.size() != getFieldTypes().size())
    return emitOpError() << "'" << WorldLayout::kDefaultsAttr
                         << "' says a value, or unit, for each field";
  for (auto [name, typeAttr, value] :
       llvm::zip(getFieldNames(), getFieldTypes(), defaults)) {
    if (isa<UnitAttr>(value))
      continue;
    Type type = cast<TypeAttr>(typeAttr).getValue();
    std::optional<APInt> bits = storedBits(value);
    bool number = isa<IntegerType, FloatType, IndexType, TextType, EnumType>(
        type);
    // (A bool is a bit, stored in a byte.)
    unsigned width = type.isInteger(1) ? 1 : 8 * getStorageBytes(type);
    if (!number || !bits || bits->getBitWidth() != width ||
        isa<FloatType>(type) != isa<FloatAttr>(value))
      return emitOpError("field ")
             << name << " of type " << type << " cannot start as " << value;
  }
  return success();
}
Type ResourceOp::getFieldType(StringRef name) {
  return lookupFieldType(getFieldNames(), getFieldTypes(), name);
}

ParseResult RelationOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseRecord<RelationOp>(parser, result);
}
void RelationOp::print(OpAsmPrinter &p) { printRecord(*this, p); }
LogicalResult RelationOp::verify() {
  // Entities are stored in a tree's order, and the tree must be known to
  // live in the archetypes that are.
  if (getSorted()) {
    if (!getTree())
      return emitOpError("is 'sorted' but not a 'tree'; only a tree gives "
                         "its entities an order");
    for (bool target : {false, true})
      if (!getEndpoint(target))
        return emitOpError("is 'sorted' but does not say what its ")
               << (target ? "targets" : "sources") << " have ('"
               << (target ? "to" : "from")
               << "'): which archetypes it sorts must be known";
  }
  if (isOrdered()) {
    if (!getTree())
      return emitOpError("is 'ordered' but not a 'tree'; only a tree's "
                         "entities have siblings to be in an order");
    if (!getOrderFieldAttr())
      return emitOpError("is ordered by a component but names no field");
  }
  return verifyRecord(*this, getFieldNames(), getFieldTypes());
}
Type RelationOp::getFieldType(StringRef name) {
  return lookupFieldType(getFieldNames(), getFieldTypes(), name);
}
LogicalResult RelationOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  for (bool target : {false, true})
    if (FlatSymbolRefAttr component = getEndpoint(target))
      if (!lookupComponent(symbolTable, *this, component))
        return emitOpError("names unknown component ")
               << component << " for its " << (target ? "targets" : "sources");
  if (isOrdered()) {
    ComponentOp component =
        lookupComponent(symbolTable, *this, getOrderComponentAttr());
    if (!component)
      return emitOpError("is ordered by unknown component ")
             << getOrderComponentAttr();
    Type type = component.getFieldType(*getOrderField());
    if (!type)
      return emitOpError("is ordered by ")
             << getOrderComponentAttr() << " \"" << *getOrderField()
             << "\", but the component has no such field";
    if (!type.isSignlessInteger() || type.isInteger(1))
      return emitOpError("is ordered by a field of type ")
             << type << "; the children are ordered by an integer";
  }
  return success();
}

LogicalResult OtherOp::verify() {
  if (!getRef().getType().isUp())
    return emitOpError("asks for the entity of a ref to the visited "
                       "entity's own component; 'ent.entity' is that");
  return success();
}

LogicalResult BoundOp::verify() {
  if (!getRef().getType().getIsOptional())
    return emitOpError("asks whether a ref leads anywhere that always does: "
                       "only an 'optional' ref may not");
  return success();
}

//===----------------------------------------------------------------------===//
// ArchetypeOp
//===----------------------------------------------------------------------===//

LogicalResult ArchetypeOp::verify() {
  if (getComponents().empty())
    return emitOpError("must contain at least one component");
  llvm::SmallPtrSet<Attribute, 8> seen;
  for (Attribute attr : getComponents())
    if (!seen.insert(attr).second)
      return emitOpError("lists component ") << attr << " more than once";
  if (ArrayAttr optional = getOptionalAttr())
    for (Attribute attr : optional)
      if (!llvm::is_contained(getComponents(), attr))
        return emitOpError("marks ")
               << attr << " optional but does not list it as a component";
  return success();
}

LogicalResult
ArchetypeOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  for (Attribute attr : getComponents()) {
    auto ref = cast<FlatSymbolRefAttr>(attr);
    if (!lookupComponent(symbolTable, *this, ref))
      return emitOpError("contains unknown component ") << ref;
  }
  if (ArrayAttr optional = getOptionalAttr())
    for (Attribute attr : optional) {
      auto ref = cast<FlatSymbolRefAttr>(attr);
      if (lookupComponent(symbolTable, *this, ref).getApart())
        return emitOpError("holds ")
               << ref << " optionally, but the entities with " << ref
               << " are stored apart ('apart' where it is declared)";
    }
  return success();
}

bool ArchetypeOp::contains(FlatSymbolRefAttr component) {
  return llvm::is_contained(getComponents(), component);
}

bool ArchetypeOp::isOptional(FlatSymbolRefAttr component) {
  ArrayAttr optional = getOptionalAttr();
  return optional && llvm::is_contained(optional, component);
}

/// The first op in `op` (or `op` itself) that a condition may not hold:
/// it holds resource reads, ops free of side effects, and ops whose
/// effects are those of what they hold (an `scf.if`, which `&&` and `||`
/// make of a right side that is worked out only where it counts).
static Operation *notInCondition(Operation &op) {
  if (isa<ReadOp>(op))
    return nullptr;
  if (op.getNumRegions() == 0)
    return isMemoryEffectFree(&op) ? nullptr : &op;
  if (!op.hasTrait<OpTrait::HasRecursiveMemoryEffects>())
    return &op;
  for (Region &region : op.getRegions())
    for (Block &block : region)
      for (Operation &nested : block)
        if (Operation *bad = notInCondition(nested))
          return bad;
  return nullptr;
}

/// A run or schedule condition: empty, or one block of resource reads and
/// ops free of side effects, ending in `ent.yield` of an i1.
static LogicalResult verifyCondition(Operation *op, Region &condition) {
  if (condition.empty())
    return success();
  auto yield = dyn_cast<YieldOp>(condition.front().getTerminator());
  if (!yield || yield.getResults().size() != 1 ||
      !yield.getResults()[0].getType().isInteger(1))
    return op->emitOpError("condition must end in 'ent.yield' of an i1");
  for (Operation &nested : condition.front().without_terminator())
    if (Operation *bad = notInCondition(nested))
      return bad->emitOpError("is not allowed in a condition; a condition "
                              "reads resources and computes with ops free "
                              "of side effects");
  return success();
}

//===----------------------------------------------------------------------===//
// SystemOp
//===----------------------------------------------------------------------===//

// ent.system @name(%arg: T, ...) (reads [@A, ...])? (writes [@B, ...])?
//     (attributes {...})? { body }
ParseResult SystemOp::parse(OpAsmParser &parser, OperationState &result) {
  StringAttr name;
  if (parser.parseSymbolName(name, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();

  // Declared access is optional; either list makes it a contract.
  ArrayAttr reads, writes;
  bool gpu = false;
  auto parseAccess = [&]() -> ParseResult {
    gpu = succeeded(parser.parseOptionalKeyword("gpu"));
    if (succeeded(parser.parseOptionalKeyword("reads")) &&
        parser.parseAttribute(reads))
      return failure();
    if (succeeded(parser.parseOptionalKeyword("writes")) &&
        parser.parseAttribute(writes))
      return failure();
    return success();
  };
  if (parseArgsAndBody<SystemOp>(parser, result, parseAccess))
    return failure();
  if (reads)
    result.addAttribute(getReadsAttrName(result.name), reads);
  if (writes)
    result.addAttribute(getWritesAttrName(result.name), writes);
  if (gpu)
    result.addAttribute(getGpuAttrName(result.name),
                        parser.getBuilder().getUnitAttr());
  return success();
}

void SystemOp::print(OpAsmPrinter &p) {
  p << " ";
  p.printSymbolName(getSymName());
  printArgs(p, getBody());
  if (getGpu())
    p << " gpu";
  if (ArrayAttr reads = getReadsAttr())
    p << " reads " << reads;
  if (ArrayAttr writes = getWritesAttr())
    p << " writes " << writes;
  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getSymNameAttrName(), getReadsAttrName(), getWritesAttrName(),
       getGpuAttrName()});
  printBody(p, getBody());
}

/// The `reads` and `writes` lists of a system or an extern system: flat
/// symbol references, none twice.
static LogicalResult verifyAccessLists(Operation *op, ArrayAttr reads,
                                       ArrayAttr writes) {
  llvm::SmallPtrSet<Attribute, 8> seen;
  for (auto [listName, list] : {std::pair<StringRef, ArrayAttr>{"reads", reads},
                                std::pair<StringRef, ArrayAttr>{"writes", writes}}) {
    if (!list)
      continue;
    for (Attribute attr : list) {
      if (!isa<FlatSymbolRefAttr>(attr))
        return op->emitOpError("'") << listName << "' entry " << attr
                                    << " must be a flat symbol reference";
      if (!seen.insert(attr).second)
        return op->emitOpError("lists ")
               << attr
               << " more than once; 'writes' already implies read access";
    }
  }
  return success();
}

/// What those lists may name.
static LogicalResult verifyAccessSymbols(SymbolTableCollection &symbolTable,
                                         Operation *op, ArrayAttr reads,
                                         ArrayAttr writes) {
  for (ArrayAttr list : {reads, writes}) {
    if (!list)
      continue;
    for (Attribute attr : list) {
      auto ref = cast<FlatSymbolRefAttr>(attr);
      Operation *target = symbolTable.lookupNearestSymbolFrom(op, ref);
      if (!isa_and_nonnull<ComponentOp, ResourceOp, ArchetypeOp, RelationOp,
                           BufferOp>(target))
        return op->emitOpError("declares access to unknown component, "
                               "resource, relation "
                               "or archetype ")
               << ref;
      if (isa<ArchetypeOp>(target) && list == reads)
        return op->emitOpError("lists archetype ")
               << ref
               << " in 'reads'; archetypes are declared in 'writes', by "
                  "systems that spawn or despawn their entities";
    }
  }
  return success();
}

LogicalResult SystemOp::verify() {
  if (failed(verifyNoRefParams(*this, getBody())))
    return failure();
  return verifyAccessLists(*this, getReadsAttr(), getWritesAttr());
}

/// An `assert` of the program: a `cf.assert` the parser made and marked
/// (the lowering makes others, for its own checks).
static bool isAssert(Operation *op) { return op->hasAttr("ent.assert"); }
static constexpr const char *kAssertNotForGpu =
    "has an 'assert', which stops the program: the GPU cannot do that. Put "
    "it in a system of its own, not 'gpu'";

/// Why the function `callee` (and what it calls) cannot run on the GPU,
/// or nothing if it can.
static std::optional<std::string>
notForGpu(SymbolTableCollection &symbolTable, Operation *from,
          FlatSymbolRefAttr callee, llvm::SmallPtrSetImpl<Operation *> &seen) {
  auto function = symbolTable.lookupNearestSymbolFrom<FunctionOp>(from, callee);
  if (!function || !seen.insert(function).second)
    return std::nullopt;
  // (A proc of the program that changes only rows it is given, a window
  // of the entity's, acts on nothing else.)
  if (function.getProc() &&
      (!function.isDefined() ||
       llvm::any_of(function.getParams().getAsValueRange<TypeAttr>(),
                    llvm::IsaPred<BufferType>)))
    return "calls the proc '" + function.getSymName().str() +
           "', which acts on the outside, from the CPU";
  if (!function.isDefined())
    return "calls '" + function.getSymName().str() +
           "', an extern fn: its C runs on the CPU, and a GPU's own "
           "functions would not round as the machine's library does";
  std::optional<std::string> why;
  function.getBody().walk([&](Operation *op) {
    if (isAssert(op)) {
      why = "calls '" + function.getSymName().str() + "', which " +
            kAssertNotForGpu;
      return WalkResult::interrupt();
    }
    if (auto invoke = dyn_cast<InvokeOp>(op))
      if (std::optional<std::string> inner = notForGpu(
              symbolTable, function, invoke.getCalleeAttr(), seen)) {
        why = "calls '" + function.getSymName().str() + "', which " + *inner;
        return WalkResult::interrupt();
      }
    return WalkResult::advance();
  });
  return why;
}

/// Whether `type` is a text, of a given length or any.
static bool isText(Type type) { return isa<TextType, StringType>(type); }

/// What keeps an op of a query of a `gpu` system off the GPU, or nothing.
/// G1 runs a query there where it only touches its own entity and reads
/// what every entity reads alike (docs/gpu.md).
static std::optional<std::string>
notForGpu(SymbolTableCollection &symbolTable, Operation *op) {
  // What is sent to another entity or accumulated into a unique: whole
  // numbers by `+=`, `-=`, `min=`, `max=`, and fractions into a unique by
  // `min=`, `max=`, which give the same in any order, so the GPU combines
  // them as they are sent (atomically).
  // What is combined into a parent (along a tree of one level: the
  // lowering sees to that) is combined so too.
  if (auto combine = dyn_cast<CombineOp>(op)) {
    auto whole = dyn_cast<IntegerType>(combine.getValue().getType());
    if (!whole || whole.getWidth() == 1)
      return std::string("combines into a parent a value that is not a "
                         "whole number: combined in the order of the "
                         "entities, which the GPU does not keep");
  }
  if (isa<ApplyOp, AccumulateOp>(op)) {
    auto apply = dyn_cast<ApplyOp>(op);
    Value value = apply ? apply.getValue() : cast<AccumulateOp>(op).getValue();
    StringRef rule = apply ? apply.getRule() : cast<AccumulateOp>(op).getRule();
    auto whole = dyn_cast<IntegerType>(value.getType());
    // (A fraction's least or greatest into a unique is the same in any
    // order too: its bits in their order are a whole number's.)
    bool extreme = !apply && isa<FloatType>(value.getType()) &&
                   (rule == "min" || rule == "max");
    if ((!whole || whole.getWidth() == 1) && !extreme)
      return std::string("sends or accumulates a value that is not a whole "
                         "number: the CPU combines those in the order of the "
                         "rows, which the GPU does not keep (keep this "
                         "system on the CPU)");
    if (rule == "set")
      return std::string("sends with '=', where the last one sent wins: "
                         "which is last is the order of the rows, which the "
                         "GPU does not keep");
    // (From a loop of the body too: combined where it is sent, a value
    // needs no place of its own.)
  }
  if (isAssert(op))
    return std::string(kAssertNotForGpu);
  // (Rows given to a buffer, once for an entity at most: each row's in
  // its places, put in the order of the rows on the GPU when the `for`
  // ends, see placeAppendedOnGpu; of a `for` that goes by a field, at the
  // entity's place in the order, see verifyGpuQueries.)
  if (isa<EachOp>(op))
    return std::string("has a 'for' over other entities in its body: not "
                       "on the GPU yet");
  // Edges are gone through on the GPU (their tables are kept there too);
  // what changes them is the CPU's, and a tree's are kept otherwise.
  if (isa<ConnectOp, DisconnectOp>(op))
    return std::string("connects or disconnects edges: the relation is "
                       "sorted again on the CPU");
  if (auto edges = dyn_cast<EdgesOp>(op))
    if (auto relation = symbolTable.lookupNearestSymbolFrom<RelationOp>(
            op, edges.getRelationAttr());
        relation && relation.getTree())
      return std::string("goes along a tree's edges, which are kept where "
                         "the GPU does not reach them");
  if (isa<SpawnOp, DespawnOp>(op))
    return std::string("changes which entities there are: that is done "
                       "on the CPU");
  if (isa<SetCountOp>(op))
    return std::string("counts a set's entities, a loop over its words: "
                       "outside the 'for' it is");
  FlatSymbolRefAttr changed;
  if (auto add = dyn_cast<AddOp>(op))
    changed = add.getComponentAttr();
  else if (auto remove = dyn_cast<RemoveOp>(op))
    changed = remove.getComponentAttr();
  if (changed)
    if (auto declared =
            symbolTable.lookupNearestSymbolFrom<ComponentOp>(op, changed);
        declared && declared.getApart())
      return "moves the entity to another archetype (" +
             changed.getValue().str() +
             " is stored 'apart'): that is done on the CPU";
  if (auto of = dyn_cast<BufferOfOp>(op))
    if (symbolTable.lookupNearestSymbolFrom<ComponentOp>(op, of.getBufferAttr()))
      return std::string("gives a fn the entities of a component, which "
                         "reads other entities: not on the GPU yet");
  if (auto invoke = dyn_cast<InvokeOp>(op)) {
    llvm::SmallPtrSet<Operation *, 4> seen;
    if (std::optional<std::string> why =
            notForGpu(symbolTable, op, invoke.getCalleeAttr(), seen))
      return why;
  }
  if (llvm::any_of(op->getOperandTypes(), isText) ||
      llvm::any_of(op->getResultTypes(), isText))
    return std::string("works with a text: not on the GPU yet");
  return std::nullopt;
}

/// A `gpu` system's queries: each must be one the GPU can run. Its code
/// outside them reads and writes uniques and computes, and empties a
/// buffer, keeps its first rows, gives it rows alike or asks how many it
/// has (its count is the CPU's, the rows given filled on the GPU), or
/// empties a set or counts its entities (on the GPU, by its words): what
/// else it does to entities and buffers is for a system of its own, so
/// that every run touches the columns from one place, the CPU or the GPU.
static LogicalResult verifyGpuQueries(SymbolTableCollection &symbolTable,
                                      SystemOp system) {
  WalkResult around = system.getBody().walk<WalkOrder::PreOrder>(
      [&](Operation *op) {
        if (isa<QueryOp>(op))
          return WalkResult::skip();
        if (isa<SpawnOp, DespawnOp, LookupOp, ApplyOp, ConnectOp, DisconnectOp,
                AppendOp, BufferSetOp, BufferAtOp, BufferOfOp, TableAtOp,
                BufferCopyOp, SetAddOp, SetHasOp>(op)) {
          op->emitOpError("is in a 'gpu' system, outside its 'for's, where "
                          "its code only reads and writes uniques and empties "
                          "a buffer, keeps its first rows, gives it rows "
                          "alike or asks how many it has, or empties a set or "
                          "counts it: what it does to entities and buffers "
                          "but that goes in a system of its own");
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
  if (around.wasInterrupted())
    return failure();
  WalkResult result = system.getBody().walk([&](QueryOp query) {
    auto fail = [&](Operation *at, const Twine &why) {
      at->emitOpError("cannot run on the GPU, as its system is 'gpu': ")
          << why;
      return WalkResult::interrupt();
    };
    if (query->hasAttr(QueryOp::kTriggersAttr))
      return fail(query, "it reacts to events (`on`), which are kept "
                         "where the GPU does not reach them");
    // In the order of a field: where the body only reads and gives each
    // entity's rows to buffers, which then go at its place in the order
    // (sorted on the GPU), as on the CPU on many threads.
    if (query.hasBy()) {
      if (query.isTurn())
        return fail(query, "its entities take turns, one after another, in "
                           "the order of a field");
      Block *top = &query.getBody().front();
      WalkResult rows = query.getBody().walk([&](Operation *op) {
        if (isa<AppendOp>(op))
          return op->getBlock() == top ? WalkResult::advance()
                                       : WalkResult::interrupt();
        if (auto invoke = dyn_cast<InvokeOp>(op))
          return invoke.getProc() ? WalkResult::interrupt()
                                  : WalkResult::advance();
        if (auto handed = dyn_cast<BufferOfOp>(op))
          return handed.getResult().getType().getMut() ? WalkResult::interrupt()
                                                       : WalkResult::advance();
        // (Branches and loops of what only computes: scf's.)
        if (isa<GetOp, ReadOp, BufferAtOp, BufferLenOp, LookupOp, EntityOp,
                HasOp, BoundOp, YieldOp>(op) ||
            op->getName().getDialectNamespace() == "scf")
          return WalkResult::advance();
        if (op->getNumRegions() == 0 && isMemoryEffectFree(op))
          return WalkResult::advance();
        return WalkResult::interrupt();
      });
      if (rows.wasInterrupted())
        return fail(query, "it visits its entities in the order of a field: "
                           "on the GPU, its body only reads and gives each "
                           "entity's rows to buffers (each '+=' in the body "
                           "itself, not under an 'if' or in a loop)");
    }
    // (A parent is fine: its edge is the child's. Further up, siblings
    // and paths are not on the GPU yet.)
    for (Type type : query.getBody().getArgumentTypes())
      if (auto ref = dyn_cast<RefType>(type);
          ref && (ref.hasPath() || ref.getIsBefore() || ref.getIsAfter() ||
                  (ref.isUp() && (!ref.getIsDirect() || ref.getHops() > 1))))
        return fail(query, "it reads another entity along a tree, further "
                           "than its parent");
    std::optional<std::pair<Operation *, std::string>> bad;
    query.getBody().walk([&](Operation *op) {
      if (std::optional<std::string> why = notForGpu(symbolTable, op)) {
        bad = {op, *why};
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (bad)
      return fail(bad->first, bad->second);
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

LogicalResult SystemOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (failed(verifyAccessSymbols(symbolTable, *this, getReadsAttr(),
                                 getWritesAttr())))
    return failure();
  return getGpu() ? verifyGpuQueries(symbolTable, *this) : success();
}

bool SystemOp::hasContract() { return getReadsAttr() || getWritesAttr(); }

bool SystemOp::canWrite(FlatSymbolRefAttr component) {
  if (!hasContract())
    return true;
  ArrayAttr writes = getWritesAttr();
  return writes && llvm::is_contained(writes, component);
}

bool SystemOp::canRead(FlatSymbolRefAttr component) {
  if (canWrite(component))
    return true;
  ArrayAttr reads = getReadsAttr();
  return reads && llvm::is_contained(reads, component);
}

//===----------------------------------------------------------------------===//
// ScheduleOp
//===----------------------------------------------------------------------===//

// ent.schedule @name(%arg: T, ...) (if { ^bb0(%arg: T, ...): ... })?
//     (attributes {...})? { body }
ParseResult ScheduleOp::parse(OpAsmParser &parser, OperationState &result) {
  StringAttr name;
  if (parser.parseSymbolName(name, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();
  // The condition is the second region; parse it into a holder until the
  // body is added.
  auto condition = std::make_unique<Region>();
  auto parseCondition = [&]() -> ParseResult {
    if (failed(parser.parseOptionalKeyword("if")))
      return success();
    return parser.parseRegion(*condition);
  };
  if (parseArgsAndBody<ScheduleOp>(parser, result, parseCondition))
    return failure();
  result.addRegion(std::move(condition));
  return success();
}

void ScheduleOp::print(OpAsmPrinter &p) {
  p << " ";
  p.printSymbolName(getSymName());
  printArgs(p, getBody());
  if (!getCondition().empty()) {
    p << " if ";
    p.printRegion(getCondition(), /*printEntryBlockArgs=*/true,
                  /*printBlockTerminators=*/true);
  }
  p.printOptionalAttrDictWithKeyword((*this)->getAttrs(),
                                     {getSymNameAttrName()});
  printBody(p, getBody());
}

LogicalResult ScheduleOp::verify() {
  if (failed(verifyNoRefParams(*this, getBody())))
    return failure();
  Region &condition = getCondition();
  if (!condition.empty() &&
      condition.front().getArgumentTypes() != getBody().getArgumentTypes())
    return emitOpError("condition must take the schedule's parameters");
  return verifyCondition(*this, condition);
}

//===----------------------------------------------------------------------===//
// ExternOp
//===----------------------------------------------------------------------===//

LogicalResult ExternOp::verify() {
  for (auto [index, type] :
       llvm::enumerate(getParams().getAsValueRange<TypeAttr>())) {
    if (isa<RefType>(type))
      return emitOpError("parameter #")
             << index
             << " is a component reference; references can only be bound "
                "by 'ent.query'";
  }
  return verifyAccessLists(*this, getReadsAttr(), getWritesAttr());
}

LogicalResult ExternOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  return verifyAccessSymbols(symbolTable, *this, getReadsAttr(),
                             getWritesAttr());
}

//===----------------------------------------------------------------------===//
// FunctionOp, InvokeOp
//===----------------------------------------------------------------------===//

/// The types a value can cross to C with.
static bool crossesToC(Type type) {
  return isa<FloatType, TextType, StringType, EnumType, IntegerType>(type);
}

//===----------------------------------------------------------------------===//
// EnumOp
//===----------------------------------------------------------------------===//

LogicalResult EnumOp::verify() {
  if (getCases().empty())
    return emitOpError("has no cases");
  if (getCases().size() > EnumType::kMaxCases)
    return emitOpError("has ")
           << getCases().size() << " cases; an enum has at most "
           << unsigned(EnumType::kMaxCases);
  llvm::StringSet<> seen;
  for (StringRef name : getCases().getAsValueRange<StringAttr>())
    if (!seen.insert(name).second)
      return emitOpError("has duplicate case '") << name << "'";
  return success();
}

// [proc] @name(T, U) [-> R]
// @name(%a: T, %b: U) -> R { body }
ParseResult FunctionOp::parse(OpAsmParser &parser, OperationState &result) {
  Builder &builder = parser.getBuilder();
  if (succeeded(parser.parseOptionalKeyword("proc")))
    result.addAttribute(getProcAttrName(result.name), builder.getUnitAttr());
  StringAttr name;
  if (parser.parseSymbolName(name, SymbolTable::getSymbolAttrName(),
                             result.attributes) ||
      parser.parseLParen())
    return failure();
  // Named parameters belong to a body, bare types to a declaration.
  SmallVector<OpAsmParser::Argument> args;
  SmallVector<Type> types;
  if (failed(parser.parseOptionalRParen())) {
    do {
      OpAsmParser::Argument arg;
      OptionalParseResult named =
          parser.parseOptionalArgument(arg, /*allowType=*/true);
      if (named.has_value()) {
        if (failed(*named))
          return failure();
        args.push_back(arg);
        types.push_back(arg.type);
      } else {
        Type type;
        if (parser.parseType(type))
          return failure();
        types.push_back(type);
      }
    } while (succeeded(parser.parseOptionalComma()));
    if (parser.parseRParen())
      return failure();
  }
  if (!args.empty() && args.size() != types.size())
    return parser.emitError(parser.getNameLoc(),
                            "names all of its parameters or none");
  result.addAttribute(getParamsAttrName(result.name),
                      builder.getTypeArrayAttr(types));
  // `-> T`, or `-> (T, U)` for several values.
  SmallVector<Type> results;
  if (succeeded(parser.parseOptionalArrow())) {
    if (succeeded(parser.parseOptionalLParen())) {
      if (parser.parseTypeList(results) || parser.parseRParen())
        return failure();
    } else {
      Type type;
      if (parser.parseType(type))
        return failure();
      results.push_back(type);
    }
  }
  result.addAttribute(getResultsAttrName(result.name),
                      builder.getTypeArrayAttr(results));
  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();
  Region *body = result.addRegion();
  OptionalParseResult parsed = parser.parseOptionalRegion(*body, args);
  if (parsed.has_value() && failed(*parsed))
    return failure();
  if (!parsed.has_value() && !args.empty())
    return parser.emitError(parser.getNameLoc(),
                            "names its parameters, so it needs a body");
  return success();
}

void FunctionOp::print(OpAsmPrinter &p) {
  if (getProc())
    p << " proc";
  p << " ";
  p.printSymbolName(getSymName());
  if (isDefined()) {
    printArgs(p, getBody());
  } else {
    p << "(";
    printParamTypes(p, *this, getParams());
    p << ")";
  }
  SmallVector<Type> results = getResultTypes();
  if (results.size() == 1)
    p << " -> " << results.front();
  else if (!results.empty())
    p << " -> (" << results << ")";
  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(), {getSymNameAttrName(), getParamsAttrName(),
                            getResultsAttrName(), getProcAttrName()});
  if (isDefined()) {
    p << " ";
    p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/true);
  }
}

LogicalResult FunctionOp::verify() {
  if (isDefined()) {
    // The program's own: any value may go in and come out. (A proc may
    // give nothing: it is called for what it does.)
    if (!getProc() && getResults().empty())
      return emitOpError("has a body, so it gives a value ('-> type')");
    if (!getBody().hasOneBlock())
      return emitOpError("body must be one block");
    SmallVector<Type> params(getParams().getAsValueRange<TypeAttr>());
    if (TypeRange(params) != TypeRange(getBody().front().getArgumentTypes()))
      return emitOpError("body's arguments do not match the parameters (")
             << params << ")";
    // (A fn only computes: what it is given it reads.)
    for (auto [index, type] : llvm::enumerate(params))
      if (auto handed = dyn_cast<BufferType>(type);
          handed && handed.getMut() && !getProc())
        return emitOpError("parameter #")
               << index << " is a buffer to change, which only a proc is "
               << "given";
    return verifyNoRefParams(*this, getBody());
  }
  for (auto [index, type] :
       llvm::enumerate(getParams().getAsValueRange<TypeAttr>())) {
    if (isa<BufferType>(type)) {
      // (Its rows are read while the function runs: not what the same
      // arguments give the same result for.)
      if (!getProc())
        return emitOpError("parameter #")
               << index << " is a buffer, which only a proc is handed";
    } else if (!crossesToC(type)) {
      return emitOpError("parameter #")
             << index << " has type " << type
             << ", which cannot be passed to C";
    }
  }
  if (getResults().size() > 1)
    return emitOpError("gives several values, which C cannot give back");
  if (std::optional<Type> result = getResult()) {
    // (A text of any length: the address of a block, ent_text_new's.)
    if (isa<TextType>(*result))
      return emitOpError("gives a text of a capacity, which C cannot give "
                         "back (it gives a text of any length)");
    if (isa<StringType>(*result))
      return success();
    if (!crossesToC(*result))
      return emitOpError("gives a ")
             << *result << ", which C cannot give back";
  }
  return success();
}

LogicalResult FunctionOp::verifyRegions() {
  if (!isDefined())
    return success();
  auto yield = dyn_cast<YieldOp>(&getBody().front().back());
  SmallVector<Type> results = getResultTypes();
  if (!yield || TypeRange(results) != yield.getResults().getTypes()) {
    if (results.empty())
      return emitOpError("body must end with 'ent.yield' of nothing");
    InFlightDiagnostic diag =
        emitOpError("body must end with 'ent.yield' of ");
    if (results.size() == 1)
      return diag << "one " << results.front() << ", the function's value";
    return diag << "(" << results << "), the function's values";
  }
  // Only computing: nothing of the world, nothing that acts. (A proc
  // acts by the procs it calls, and has nothing of the world either.)
  LogicalResult result = success();
  getBody().walk([&](Operation *op) {
    if (op == yield.getOperation() ||
        op->getName().getDialectNamespace() != "ent")
      return;
    auto invoke = dyn_cast<InvokeOp>(op);
    if (isa<SameOp, NobodyOp, TableAtOp, TextConstantOp, TextOfOp, TextCutOp,
            TextLengthOp, TextAtOp, TextHashOp, TextEqualOp, TextJoinOp,
            TextKeepOp, RowsStartOp, RowsCountOp, HashOp>(op) ||
        (invoke && (!invoke.getProc() || getProc())))
      return;
    // (What a unique index declares stops the program, in a proc.)
    if (isa<IndexDuplicateOp>(op) && getProc())
      return;
    // (A buffer it was given: each of these says for itself whether it
    // was, and given to be changed.)
    if (isa<BufferAtOp, BufferLenOp, BufferSetOp, BufferFillOp,
            BufferKeepOp, AppendOp, ClearOp, BufferRowsOp, RowsCheckOp>(op))
      return;
    // (And the entities of a component it was given: read, gone through,
    // set and spawned, each of which says for itself whether it may.)
    if (isa<LookupOp, ApplyOp, SpawnOp, EachOp>(op))
      return;
    if (isa<GetOp, YieldOp>(op) && op->getParentOfType<EachOp>())
      return;
    if (succeeded(result))
      result = op->emitOpError(invoke ? "calls a proc in a function's body; "
                                        "a function only computes"
                                      : "cannot be in a function's body; a "
                                        "function only computes from its "
                                        "parameters");
  });
  return result;
}

LogicalResult InvokeOp::verify() {
  if (!(*this)->getParentOfType<SystemOp>() &&
      !(*this)->getParentOfType<FunctionOp>())
    return emitOpError("must be inside 'ent.system' or a function's body; "
                       "conditions and the entry point only read uniques "
                       "and compute");
  return success();
}

LogicalResult InvokeOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto function =
      symbolTable.lookupNearestSymbolFrom<FunctionOp>(*this, getCalleeAttr());
  if (!function)
    return emitOpError("references unknown function ") << getCalleeAttr();
  SmallVector<Type> params(function.getParams().getAsValueRange<TypeAttr>());
  // (A buffer given to be changed may be passed on to be read.)
  bool same = params.size() == getArgs().size();
  for (auto [param, arg] : llvm::zip(params, getArgs().getTypes())) {
    if (!same)
      break;
    auto wanted = dyn_cast<BufferType>(param);
    auto handed = dyn_cast<BufferType>(arg);
    same = param == arg ||
           (wanted && handed && wanted.getName() == handed.getName() &&
            !wanted.getMut());
  }
  if (!same)
    return emitOpError("argument types (")
           << getArgs().getTypes() << ") do not match the parameters ("
           << params << ") of function " << getCalleeAttr();
  SmallVector<Type> declared = function.getResultTypes();
  if (TypeRange(declared) != getResults().getTypes())
    return emitOpError("result does not match what function ")
           << getCalleeAttr() << " gives";
  if (function.getProc() != getProc())
    return emitOpError(getProc() ? "is marked 'proc', but " : "calls ")
           << getCalleeAttr()
           << (getProc() ? " is not one" : ", a proc, without 'proc'");
  return success();
}

void InvokeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // A proc acts on the outside, which no resource here stands for. A fn
  // that is given a buffer reads its rows.
  // Coverage probes write a private hit map even though their result
  // is constant. Keep them in their source block through optimization.
  if ((*this)->hasAttr("ent.debug_step")) {
    effects.emplace_back(MemoryEffects::Read::get());
    effects.emplace_back(MemoryEffects::Write::get());
    return;
  }
  if ((*this)->hasAttr("ent.coverage")) {
    effects.emplace_back(MemoryEffects::Write::get());
    return;
  }
  if (!getProc()) {
    if (llvm::any_of(getArgs().getTypes(),
                     [](Type type) { return isa<BufferType>(type); }))
      effects.emplace_back(MemoryEffects::Read::get());
    return;
  }
  effects.emplace_back(MemoryEffects::Read::get());
  effects.emplace_back(MemoryEffects::Write::get());
}

//===----------------------------------------------------------------------===//
// MainOp, CallOp, LoopOp
//===----------------------------------------------------------------------===//

/// The body of the entry point or of a loop in it: schedule calls, loops,
/// resource reads and ops free of side effects.
static LogicalResult verifyEntryBody(Block &body) {
  for (Operation &op : body.without_terminator()) {
    if (isa<CallOp, LoopOp, ReadOp>(op))
      continue;
    if (op.getNumRegions() == 0 && isMemoryEffectFree(&op))
      continue;
    return op.emitOpError("is not allowed in 'ent.main'; the entry point "
                          "calls schedules, loops, reads resources and "
                          "computes with ops free of side effects");
  }
  return success();
}

LogicalResult MainOp::verify() {
  for (Operation *op = getOperation()->getPrevNode(); op;
       op = op->getPrevNode())
    if (isa<MainOp>(op)) {
      InFlightDiagnostic diag =
          emitOpError("is the second entry point; a program has one");
      diag.attachNote(op->getLoc()) << "the other is here";
      return diag;
    }
  if (cast<YieldOp>(getBody().front().getTerminator()).getNumOperands() != 0)
    return emitOpError("body must not yield a value");
  return verifyEntryBody(getBody().front());
}

LogicalResult LoopOp::verify() {
  auto yield = cast<YieldOp>(getBody().front().getTerminator());
  if (yield.getNumOperands() > 1 ||
      (yield.getNumOperands() == 1 &&
       !yield.getResults()[0].getType().isInteger(1)))
    return emitOpError("body must end in 'ent.yield' of nothing (repeat "
                       "forever) or of an i1 (stop if true)");
  return verifyEntryBody(getBody().front());
}

LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (auto system = (*this)->getParentOfType<SystemOp>();
      system && !system->hasAttr("ent.test_name"))
    return emitOpError("only a test can run a schedule from a system");
  auto schedule =
      symbolTable.lookupNearestSymbolFrom<ScheduleOp>(*this, getScheduleAttr());
  if (!schedule)
    return emitOpError("references unknown schedule ") << getScheduleAttr();
  TypeRange params = schedule.getBody().getArgumentTypes();
  if (params != getArgs().getTypes())
    return emitOpError("argument types (")
           << getArgs().getTypes() << ") do not match the parameters ("
           << params << ") of schedule " << getScheduleAttr();
  return success();
}

//===----------------------------------------------------------------------===//
// StageOp
//===----------------------------------------------------------------------===//

LogicalResult StageOp::verify() {
  for (Operation &op : getBody().front().without_terminator())
    if (!isa<RunOp>(op))
      return op.emitOpError("is not allowed in 'ent.stage'; a stage holds "
                            "only 'ent.run'");
  return success();
}

//===----------------------------------------------------------------------===//
// QueryOp
//===----------------------------------------------------------------------===//

// `with [@A] without [@B] any [@C, @D] any [@E, @F]`, then
// `cascade @R`, then
// `on [changed @C "f", added @C log 4096, removed @C, changed @C]`
ParseResult QueryOp::parse(OpAsmParser &parser, OperationState &result) {
  auto parseTriggers = [&]() -> ParseResult {
    Builder &b = parser.getBuilder();
    ArrayAttr with, without;
    SmallVector<Attribute> groups;
    if (succeeded(parser.parseOptionalKeyword("with")) &&
        parser.parseAttribute(with))
      return failure();
    if (succeeded(parser.parseOptionalKeyword("without")) &&
        parser.parseAttribute(without))
      return failure();
    while (succeeded(parser.parseOptionalKeyword("any"))) {
      ArrayAttr group;
      if (parser.parseAttribute(group))
        return failure();
      groups.push_back(group);
    }
    if (with)
      result.addAttribute(kWithAttr, with);
    if (without)
      result.addAttribute(kWithoutAttr, without);
    if (!groups.empty())
      result.addAttribute(kAnyAttr, b.getArrayAttr(groups));
    if (succeeded(parser.parseOptionalKeyword("cascade"))) {
      FlatSymbolRefAttr relation;
      if (parser.parseAttribute(relation))
        return failure();
      result.addAttribute(kCascadeAttr, relation);
      if (succeeded(parser.parseOptionalKeyword("leaves"))) {
        if (parser.parseKeyword("first"))
          return failure();
        result.addAttribute(kLeavesFirstAttr, b.getUnitAttr());
      }
      for (StringRef traversal : {"bfs", "dfs"})
        if (succeeded(parser.parseOptionalKeyword(traversal)))
          result.addAttribute(kTraversalAttr, b.getStringAttr(traversal));
    }
    SmallVector<Attribute> parts;
    if (succeeded(parser.parseOptionalKeyword("listed"))) {
      FlatSymbolRefAttr buffer;
      StringAttr field;
      if (parser.parseAttribute(buffer) || parser.parseAttribute(field))
        return failure();
      result.addAttribute(kListedAttr, b.getArrayAttr({buffer, field}));
      if (succeeded(parser.parseOptionalKeyword("turn")))
        result.addAttribute(kTurnAttr, b.getUnitAttr());
    }
    if (succeeded(parser.parseOptionalKeyword("by"))) {
      FlatSymbolRefAttr component;
      StringAttr field;
      if (parser.parseAttribute(component) || parser.parseAttribute(field))
        return failure();
      result.addAttribute(kByAttr, b.getArrayAttr({component, field}));
      if (succeeded(parser.parseOptionalKeyword("turn")))
        result.addAttribute(kTurnAttr, b.getUnitAttr());
      // Its slice: `from %a : t`, `to %b : t`, `first %k`, `last %k`.
      for (StringRef part : {"from", "to", "first", "last"}) {
        if (failed(parser.parseOptionalKeyword(part)))
          continue;
        OpAsmParser::UnresolvedOperand operand;
        Type type = b.getI32Type();
        if (parser.parseOperand(operand) ||
            ((part == "from" || part == "to") && parser.parseColonType(type)) ||
            parser.resolveOperand(operand, type, result.operands))
          return failure();
        parts.push_back(b.getStringAttr(part));
      }
    }
    // The value a key is compared with: `equals %v : t` (and a text's
    // hashes, `equals_hash %h : i64`, `equals_check %c : i64`); or the
    // values it is one of, `equals_among %v : t` each, or none of,
    // `equals_except %v : t` each.
    for (StringRef part : {"equals", "equals_hash", "equals_check",
                           "equals_among", "equals_except"}) {
      bool many = part == "equals_among" || part == "equals_except";
      while (succeeded(parser.parseOptionalKeyword(part))) {
        OpAsmParser::UnresolvedOperand operand;
        Type type;
        if (parser.parseOperand(operand) || parser.parseColonType(type) ||
            parser.resolveOperand(operand, type, result.operands))
          return failure();
        parts.push_back(b.getStringAttr(part));
        if (!many)
          break;
      }
    }
    if (!parts.empty())
      result.addAttribute(kSliceAttr, b.getArrayAttr(parts));
    if (failed(parser.parseOptionalKeyword("on")))
      return success();
    Builder &builder = parser.getBuilder();
    SmallVector<Attribute> triggers;
    auto parseOne = [&]() -> ParseResult {
      StringRef kind;
      FlatSymbolRefAttr component;
      llvm::SMLoc loc = parser.getCurrentLocation();
      if (parser.parseKeyword(&kind) || parser.parseAttribute(component))
        return failure();
      if (kind != "added" && kind != "removed" && kind != "changed")
        return parser.emitError(loc, "unknown trigger '")
               << kind << "'; expected 'added', 'removed' or 'changed'";
      std::string field;
      if (kind == "changed")
        (void)parser.parseOptionalString(&field);
      SmallVector<Attribute, 4> entry{builder.getStringAttr(kind), component,
                                      builder.getStringAttr(field)};
      // `up @R`, `down @R`, `before @R`: whose event along the tree.
      for (StringRef direction : {"up", "down", "before", "after"}) {
        if (failed(parser.parseOptionalKeyword(direction)))
          continue;
        FlatSymbolRefAttr via;
        if (parser.parseAttribute(via))
          return failure();
        if (direction != "up")
          entry.push_back(builder.getStringAttr(direction));
        entry.push_back(via);
        // `hops N`, `path [...]`: which ref up the tree, as the ref says.
        if (succeeded(parser.parseOptionalKeyword("hops"))) {
          int64_t hops;
          if (parser.parseInteger(hops))
            return failure();
          entry.push_back(
              builder.getArrayAttr({builder.getI64IntegerAttr(hops)}));
        } else if (succeeded(parser.parseOptionalKeyword("path"))) {
          ArrayAttr path;
          if (parser.parseAttribute(path))
            return failure();
          entry.push_back(path);
        }
        break;
      }
      if (succeeded(parser.parseOptionalKeyword("log"))) {
        int64_t capacity;
        if (parser.parseInteger(capacity))
          return failure();
        entry.push_back(builder.getI64IntegerAttr(capacity));
      }
      triggers.push_back(builder.getArrayAttr(entry));
      return success();
    };
    if (parser.parseCommaSeparatedList(OpAsmParser::Delimiter::Square,
                                       parseOne))
      return failure();
    result.addAttribute(kTriggersAttr, builder.getArrayAttr(triggers));
    return success();
  };
  return parseArgsAndBody<QueryOp>(parser, result, parseTriggers);
}

void QueryOp::print(OpAsmPrinter &p) {
  p << " ";
  printArgs(p, getBody());
  if (auto with = (*this)->getAttrOfType<ArrayAttr>(kWithAttr))
    p << " with " << with;
  if (auto without = (*this)->getAttrOfType<ArrayAttr>(kWithoutAttr))
    p << " without " << without;
  if (auto groups = (*this)->getAttrOfType<ArrayAttr>(kAnyAttr))
    for (Attribute group : groups)
      p << " any " << group;
  if (FlatSymbolRefAttr cascade = getCascade())
    p << " cascade " << cascade << (isLeavesFirst() ? " leaves first" : "")
      << (getTraversal().empty() ? "" : " ") << getTraversal();
  if (hasByField())
    p << " by " << getByComponent() << " " << getByField()
      << (isTurn() ? " turn" : "");
  if (isListed())
    p << " listed " << getListedBuffer() << " " << getListedField()
      << (isTurn() ? " turn" : "");
  if (auto parts = (*this)->getAttrOfType<ArrayAttr>(kSliceAttr))
    for (auto [part, value] : llvm::zip(parts, getSlice())) {
      StringRef name = cast<StringAttr>(part).getValue();
      p << " " << name << " " << value;
      if (name != "first" && name != "last")
        p << " : " << value.getType();
    }
  if (auto triggers = (*this)->getAttrOfType<ArrayAttr>(kTriggersAttr)) {
    p << " on [";
    llvm::interleaveComma(triggers, p, [&](Attribute attr) {
      auto entry = cast<ArrayAttr>(attr);
      p << cast<StringAttr>(entry[0]).getValue() << " " << entry[1];
      if (!cast<StringAttr>(entry[2]).getValue().empty())
        p << " " << entry[2];
      StringRef direction = "up";
      for (Attribute extra : entry.getValue().drop_front(3)) {
        if (auto capacity = dyn_cast<IntegerAttr>(extra))
          p << " log " << capacity.getInt();
        else if (auto steps = dyn_cast<ArrayAttr>(extra)) {
          if (steps.size() == 1 && isa<IntegerAttr>(steps[0]))
            p << " hops " << cast<IntegerAttr>(steps[0]).getInt();
          else
            p << " path " << steps;
        } else if (auto where = dyn_cast<StringAttr>(extra))
          direction = where.getValue();
        else
          p << " " << direction << " " << extra;
      }
    });
    p << "]";
  }
  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(), {kTriggersAttr, kWithAttr, kWithoutAttr, kAnyAttr,
                            kCascadeAttr, kLeavesFirstAttr, kTraversalAttr,
                            kByAttr, kTurnAttr, kSliceAttr, kListedAttr});
  printBody(p, getBody());
}

void QueryOp::dropEquals() {
  auto parts = (*this)->getAttrOfType<ArrayAttr>(kSliceAttr);
  (*this)->removeAttr(kKeyEqualsAttr);
  if (!parts)
    return;
  SmallVector<Attribute> kept;
  SmallVector<Value> values;
  for (auto [name, value] : llvm::zip(parts, getSlice()))
    if (!cast<StringAttr>(name).getValue().starts_with("equals")) {
      kept.push_back(name);
      values.push_back(value);
    }
  getSliceMutable().assign(values);
  if (kept.empty())
    (*this)->removeAttr(kSliceAttr);
  else
    (*this)->setAttr(kSliceAttr, ArrayAttr::get(getContext(), kept));
}

Value QueryOp::getSlicePart(StringRef part) {
  auto parts = (*this)->getAttrOfType<ArrayAttr>(kSliceAttr);
  if (!parts)
    return Value();
  for (auto [name, value] : llvm::zip(parts, getSlice()))
    if (cast<StringAttr>(name).getValue() == part)
      return value;
  return Value();
}

SmallVector<Value> QueryOp::getSliceParts(StringRef part) {
  SmallVector<Value> values;
  if (auto parts = (*this)->getAttrOfType<ArrayAttr>(kSliceAttr))
    for (auto [name, value] : llvm::zip(parts, getSlice()))
      if (cast<StringAttr>(name).getValue() == part)
        values.push_back(value);
  return values;
}

/// `attr` as a list of components, or failure if it is not one.
static FailureOr<SmallVector<FlatSymbolRefAttr>>
componentList(Attribute attr) {
  auto list = dyn_cast<ArrayAttr>(attr);
  if (!list)
    return failure();
  SmallVector<FlatSymbolRefAttr> components;
  for (Attribute entry : list) {
    auto ref = dyn_cast<FlatSymbolRefAttr>(entry);
    if (!ref)
      return failure();
    components.push_back(ref);
  }
  return components;
}

SmallVector<FlatSymbolRefAttr> QueryOp::getRequired() {
  SmallVector<FlatSymbolRefAttr> required;
  for (Type type : getBody().getArgumentTypes())
    if (auto ref = dyn_cast<RefType>(type);
        ref && !ref.isUp() && !ref.getIsOptional())
      required.push_back(ref.getComponent());
  if (Attribute with = (*this)->getAttr(kWithAttr))
    if (auto list = componentList(with); succeeded(list))
      required.append(list->begin(), list->end());
  return required;
}

bool QueryOp::hasUpRefs() {
  return llvm::any_of(getBody().getArgumentTypes(), [](Type type) {
    auto ref = dyn_cast<RefType>(type);
    return ref && ref.isUp();
  });
}

SmallVector<FlatSymbolRefAttr> QueryOp::getWithout() {
  if (Attribute without = (*this)->getAttr(kWithoutAttr))
    if (auto list = componentList(without); succeeded(list))
      return *list;
  return {};
}

SmallVector<SmallVector<FlatSymbolRefAttr>> QueryOp::getAnyGroups() {
  SmallVector<SmallVector<FlatSymbolRefAttr>> groups;
  if (auto list = (*this)->getAttrOfType<ArrayAttr>(kAnyAttr))
    for (Attribute group : list)
      if (auto components = componentList(group); succeeded(components))
        groups.push_back(*components);
  return groups;
}

LogicalResult QueryOp::verify() {
  Block &body = getBody().front();
  // A slice: of a query that goes by a field, not in turns; `first` or
  // `last`, whole numbers.
  auto parts = (*this)->getAttrOfType<ArrayAttr>(kSliceAttr);
  if (!getSlice().empty() || parts) {
    if (!parts || parts.size() != getSlice().size())
      return emitOpError("'") << kSliceAttr << "' names each slice operand";
    bool sliced = llvm::any_of(parts, [](Attribute part) {
      return !cast<StringAttr>(part).getValue().starts_with("equals");
    });
    if (sliced && !hasByField())
      return emitOpError("has a slice (from, to, first, last) but does not "
                         "go by a field");
    if ((getSlicePart("equals") || getSlicePart("equals_among") ||
         getSlicePart("equals_except")) &&
        !(*this)->getAttr(kKeyEqualsAttr))
      return emitOpError("has a value a key equals but no '")
             << kKeyEqualsAttr << "'";
    if (sliced && isTurn())
      return emitOpError("takes turns and has a slice (from, to, first, "
                         "last): not yet");
    if (getSlicePart("first") && getSlicePart("last"))
      return emitOpError("has both 'first' and 'last'");
    for (StringRef part : {"first", "last"})
      if (Value count = getSlicePart(part);
          count && !count.getType().isInteger(32))
        return emitOpError("'") << part << "' takes an i32";
  }
  for (StringRef name : {kWithAttr, kWithoutAttr})
    if (Attribute attr = (*this)->getAttr(name))
      if (failed(componentList(attr)))
        return emitOpError("'") << name << "' must be a list of components";
  if (Attribute attr = (*this)->getAttr(kAnyAttr)) {
    auto groups = dyn_cast<ArrayAttr>(attr);
    if (!groups)
      return emitOpError("'any' must be a list of component lists");
    for (Attribute group : groups) {
      FailureOr<SmallVector<FlatSymbolRefAttr>> list = componentList(group);
      if (failed(list))
        return emitOpError("'any' must be a list of component lists");
      if (list->size() < 2)
        return emitOpError("an 'any' group needs at least two components; "
                           "use 'with' for one");
    }
  }
  for (BlockArgument arg : body.getArguments())
    if (!isa<RefType>(arg.getType()))
      return emitOpError("argument #")
             << arg.getArgNumber() << " must be an !ent.ref, got "
             << arg.getType();
  if (getRequired().empty() && getWithout().empty() && getAnyGroups().empty())
    return emitOpError("must bind or filter by at least one component");
  // In a system, or in a loop or a branch of one.
  Operation *parent = (*this)->getParentOp();
  while (parent && (parent->getName().getStringRef() == "scf.for" ||
                    parent->getName().getStringRef() == "scf.while" ||
                    parent->getName().getStringRef() == "scf.if"))
    parent = parent->getParentOp();
  if (!parent || !isa<SystemOp>(parent))
    return emitOpError("expects to be an op of a system, or of an 'scf.for', "
                       "'scf.while' or 'scf.if' in one");

  // Every component appears in at most one term: two would be redundant
  // (with, any) or contradict each other (without).
  llvm::SmallPtrSet<Attribute, 8> terms;
  auto addTerm = [&](FlatSymbolRefAttr component) -> LogicalResult {
    if (!terms.insert(component).second)
      return emitOpError("names component ")
             << component << " in more than one binding or filter";
    return success();
  };
  for (FlatSymbolRefAttr component : getWithout())
    if (failed(addTerm(component)))
      return failure();
  for (auto &group : getAnyGroups())
    for (FlatSymbolRefAttr component : group)
      if (failed(addTerm(component)))
        return failure();
  if (auto with = (*this)->getAttr(kWithAttr))
    for (FlatSymbolRefAttr component : *componentList(with))
      if (failed(addTerm(component)))
        return failure();

  if (Attribute attr = (*this)->getAttr(kCascadeAttr))
    if (!isa<FlatSymbolRefAttr>(attr))
      return emitOpError("'cascade' must name a relation");
  if (isTurn() && !hasBy())
    return emitOpError("is 'turn' without a 'by' or 'listed': its entities "
                       "take their turns in the order of a field or of a "
                       "buffer's rows");
  if (isListed()) {
    if (!getListedBuffer() || !getListedField())
      return emitOpError("'listed' must name a buffer and a field of it");
    if (hasByField() || getCascade() || (*this)->hasAttr(kTriggersAttr))
      return emitOpError("visits the entities a buffer lists, in its order: "
                         "not by a field, along a tree or by what changed");
  }
  if (hasByField()) {
    if (!getByComponent() || !getByField())
      return emitOpError("'by' must name a component and a field of it");
    if (getCascade())
      return emitOpError("goes 'by' a field and cascades along a tree; "
                         "it has one order");
    // (Reactive, of its own entity's events: the entities they name are
    // put in the order. Not of another entity's, along a tree.)
    if ((*this)->hasAttr(kTriggersAttr))
      for (const Trigger &trigger : getTriggers(*this))
        if (trigger.via || trigger.where != Trigger::Own ||
            trigger.kind == Trigger::Connected)
          return emitOpError("goes 'by' a field and reacts to an event of "
                             "another entity along a tree, which is not "
                             "supported yet");
    if (!llvm::is_contained(getRequired(), getByComponent()))
      return emitOpError("goes by a field of ")
             << getByComponent()
             << ", which its entities need not have: bind it or name it "
                "in 'with'";
    for (BlockArgument arg : body.getArguments())
      if (cast<RefType>(arg.getType()).isUp())
        return emitOpError("goes 'by' a field and binds a component of "
                           "another entity along a tree, which is not "
                           "supported yet");
  }
  if (isLeavesFirst() && !getCascade())
    return emitOpError("is 'leaves first' without a 'cascade'");
  if ((*this)->hasAttr(kTraversalAttr)) {
    if (!getCascade())
      return emitOpError("has a traversal without a 'cascade'");
    if (getTraversal() != "bfs" && getTraversal() != "dfs")
      return emitOpError("has unknown traversal '")
             << getTraversal() << "'; expected 'bfs' or 'dfs'";
  }
  llvm::SmallPtrSet<Attribute, 8> seen;
  llvm::SmallDenseSet<std::tuple<Attribute, Attribute, Attribute>, 4>
      seenWays;
  for (BlockArgument arg : body.getArguments()) {
    auto refType = cast<RefType>(arg.getType());
    bool sibling = refType.getIsBefore() || refType.getIsAfter();
    if (refType.getHops() == 0 ||
        (refType.getHops() != 1 && !refType.getIsDirect()))
      return emitOpError("argument #")
             << arg.getArgNumber() << " is " << refType
             << "; steps are counted from 1, up to a parent";
    if (!refType.isUp() && sibling)
      return emitOpError("argument #")
             << arg.getArgNumber() << " is " << refType
             << "; only a ref up or before a tree can be that";
    if (!refType.isUp() && refType.getIsOptional() && refType.getIsMutable())
      return emitOpError("binds ")
             << refType
             << "; a component the entity may not have is only read";
    if (sibling && refType.getIsMutable())
      return emitOpError("binds ")
             << refType << "; a sibling is only read";
    if (refType.hasPath() && refType.getIsMutable())
      return emitOpError("binds ")
             << refType << "; what a path of steps leads to is only read";
    if (refType.isUp()) {
      // An ancestor's component (or a sibling's): another entity's, so it
      // may also be bound or filtered by for the entity itself.
      // (Each way to another entity apart: up by its steps, before,
      // after.)
      Attribute way = refType.hasPath()
                          ? Attribute(refType.getPath())
                          : Builder(getContext())
                                .getI64IntegerAttr(
                                    refType.getIsBefore()   ? -1
                                    : refType.getIsAfter()  ? -2
                                    : refType.getIsDirect() ? refType.getHops()
                                                            : 0);
      if (!seenWays.insert({refType.getComponent(), refType.getVia(), way})
               .second)
        return emitOpError("binds component ")
               << refType.getComponent()
               << (refType.getIsBefore()  ? " before "
                   : refType.getIsAfter() ? " after "
                                          : " up ")
               << refType.getVia() << " more than once";
      for (Operation *user : arg.getUsers())
        if (!isa<GetOp, CombineOp, BoundOp, OtherOp>(user))
          return user->emitOpError("uses component reference #")
                 << arg.getArgNumber()
                 << "; a reference 'up' a relation may only be used by "
                    "'ent.get' and 'ent.combine'";
      continue;
    }
    // Two refs to the same component of one entity would alias.
    if (!seen.insert(refType.getComponent()).second)
      return emitOpError("binds component ")
             << refType.getComponent() << " more than once";
    if (terms.contains(refType.getComponent()))
      return emitOpError("names component ")
             << refType.getComponent()
             << " in more than one binding or filter";
    // Lowering replaces refs by an index into the matched archetype's
    // columns, which only works if nothing else holds on to them.
    for (Operation *user : arg.getUsers())
      if (!isa<GetOp, SetOp>(user) &&
          !(isa<BoundOp>(user) && refType.getIsOptional()))
        return user->emitOpError("uses component reference #")
               << arg.getArgNumber()
               << "; references may only be used by 'ent.get' and 'ent.set'";
  }

  // A cascading query runs as one query per depth. What it sends (applies,
  // accumulates) lands when the depth that sent it is through; it despawns
  // when all of it has run, like any query. What else changes which
  // entities there are, or the tree, has no place in it yet.
  // (So for a query that goes by a field and is one query still: what it
  // sends is combined as it goes, in its order.)
  bool byField = hasBy() && !isTurn();
  if (byField) {
    Operation *reader = nullptr;
    getBody().walk([&](AppendOp append) {
      getBody().walk([&](Operation *op) {
        if (isa<BufferLenOp, BufferAtOp>(op) &&
            op->getAttr("buffer") == append.getBufferAttr())
          reader = op;
      });
    });
    if (reader)
      return reader->emitOpError("reads a buffer that the query, which goes "
                                 "by a field, appends to: the rows are "
                                 "there as it goes ('turn' makes that what "
                                 "is meant)");
  }
  if (getCascade() || byField) {
    // Nothing of the query may see what a depth sends part way: an entity
    // of the same depth would see what those visited before it sent.
    Operation *sender = nullptr, *seer = nullptr;
    getBody().walk([&](Operation *op) {
      if (sender)
        return;
      if (auto accumulate = dyn_cast<AccumulateOp>(op)) {
        // (Depth first there is one order, an entity and all below it
        // before the next: each sees what those before it added to a
        // unique.)
        if (getTraversal() == "dfs")
          return;
        getBody().walk([&](ReadOp read) {
          if (!seer && read.getResourceAttr() == accumulate.getResourceAttr() &&
              read.getField() == accumulate.getField())
            seer = read;
        });
      } else if (auto apply = dyn_cast<ApplyOp>(op)) {
        getBody().walk([&](Operation *other) {
          if (seer)
            return;
          FlatSymbolRefAttr component;
          StringRef field;
          if (auto get = dyn_cast<GetOp>(other)) {
            component = get.getRef().getType().getComponent();
            field = get.getField();
          } else if (auto set = dyn_cast<SetOp>(other)) {
            component = set.getRef().getType().getComponent();
            field = set.getField();
          } else if (auto lookup = dyn_cast<LookupOp>(other)) {
            // (One that only asks whether the entity has the component, as
            // a loop over edges to `v: mut C` does, reads nothing of it.)
            if (lookup.getValue().use_empty())
              return;
            component = lookup.getComponentAttr();
            field = lookup.getField();
          } else if (isa<AddOp>(other)) {
            // (which sets every field of its component)
            if (other->getAttr("component") == apply.getComponentAttr())
              seer = other;
            return;
          } else {
            return;
          }
          if (component == apply.getComponentAttr() &&
              field == apply.getField())
            seer = other;
        });
      }
      if (seer)
        sender = op;
    });
    if (sender) {
      InFlightDiagnostic diag =
          sender->emitOpError(
              byField ? "in a query that goes by a field combines into "
                        "what the query also reads or sets; it is combined "
                        "as the query goes ('turn' makes that what is "
                        "meant)"
                      : "in a cascading query combines into a field "
                        "the query also reads or sets; what an entity "
                        "sees of it would depend on the order within "
                        "its depth");
      diag.attachNote(seer->getLoc()) << "read or set here";
      return diag;
    }
  }

  // Like a lookup, a ref to an ancestor reads another entity: the query
  // must not change what it reads, unless it visits ancestors first.
  for (BlockArgument arg : body.getArguments()) {
    auto refType = cast<RefType>(arg.getType());
    if (!refType.isUp())
      continue;
    // (The sibling before is visited first where parents are.)
    // The sibling after never has been.
    bool ordered = getCascade() == refType.getVia() &&
                   !(refType.getIsBefore() && isLeavesFirst()) &&
                   !refType.getIsAfter();
    // (A path is up the tree the query goes along, all of it, or not.)
    // (And a sibling on the way may be one yet to be visited.)
    if (refType.hasPath())
      for (Attribute step : refType.getPath()) {
        StringRef kind = cast<StringAttr>(cast<ArrayAttr>(step)[0]).getValue();
        ordered &= cast<ArrayAttr>(step)[1] == getCascade() &&
                   (kind == "parent" || kind == "up");
      }
    Operation *writer = nullptr;
    StringRef what;
    getBody().walk([&](Operation *op) {
      if (writer)
        return;
      if (isa<AddOp, RemoveOp>(op) &&
          op->getAttr("component") == refType.getComponent()) {
        writer = op;
        return;
      }
      auto set = dyn_cast<SetOp>(op);
      if (ordered || !set)
        return;
      auto target = dyn_cast<RefType>(set.getRef().getType());
      if (!target || target.getComponent() != refType.getComponent())
        return;
      for (Operation *user : arg.getUsers())
        if (auto get = dyn_cast<GetOp>(user))
          if (get.getField() == set.getField()) {
            writer = op;
            what = get.getField();
          }
    });
    if (writer) {
      InFlightDiagnostic diag = emitOpError("reads ") << refType.getComponent();
      if (!what.empty())
        diag << " \"" << what << "\"";
      diag << (refType.getIsBefore()  ? " of the sibling before in "
               : refType.getIsAfter() ? " of the sibling after in "
                                      : " of an ancestor up ")
           << refType.getVia()
           << " and changes it; which entities see the old value would "
              "depend on iteration order";
      if (!what.empty() && !refType.getIsAfter())
        diag << " ('cascade " << refType.getVia()
             << (refType.getIsBefore()
                     ? "' visits siblings in order, parents first)"
                     : "' visits ancestors first)");
      diag.attachNote(writer->getLoc()) << "changed here";
      return diag;
    }
  }
  return success();
}

LogicalResult QueryOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto system = (*this)->getParentOfType<SystemOp>();
  if (FlatSymbolRefAttr set = getInSet()) {
    auto buffer = symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, set);
    if (!buffer || !buffer->hasAttr(kSetMark))
      return emitOpError("visits the entities of unknown set ") << set;
    if (system && !system.canRead(set))
      return emitOpError("visits the entities of ")
             << set << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
    if (hasBy() || getCascade() || isTurn() || (*this)->hasAttr(kTriggersAttr))
      return emitOpError("visits the entities of a set: not by a field, "
                         "along a tree, in turn or by what changed");
  }
  if (isListed()) {
    auto buffer =
        symbolTable.lookupNearestSymbolFrom<BufferOp>(*this, getListedBuffer());
    if (!buffer)
      return emitOpError("visits the entities of unknown buffer ")
             << getListedBuffer();
    bool entity = false;
    for (auto [name, type] :
         llvm::zip(buffer.getFieldNames(), buffer.getFieldTypes()))
      entity |= cast<StringAttr>(name) == getListedField() &&
                isa<EntityType>(cast<TypeAttr>(type).getValue());
    if (!entity)
      return emitOpError("visits the entities ")
             << getListedBuffer() << " lists, by its field '"
             << getListedField().getValue() << "', which is no entity";
    if (system && !system.canRead(getListedBuffer()))
      return emitOpError("reads the rows of ")
             << getListedBuffer() << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
    if (system && system.getGpu())
      return emitOpError("visits the entities a buffer lists in a 'gpu' "
                         "system: not on the GPU yet");
  }
  if (hasByField()) {
    ComponentOp component =
        lookupComponent(symbolTable, *this, getByComponent());
    if (!component)
      return emitOpError("goes by a field of unknown component ")
             << getByComponent();
    Type type = component.getFieldType(getByField().getValue());
    if (!type)
      return emitOpError("goes by '")
             << getByField().getValue() << "', which " << getByComponent()
             << " has no field of";
    if (!type.isIntOrIndex() && !type.isF32() && !type.isF64() &&
        !isa<EnumType>(type))
      return emitOpError("goes by '")
             << getByField().getValue() << "' of type " << type
             << "; the order is that of a whole number, a fraction, an "
                "enum or a bool";
    for (StringRef part : {"from", "to"})
      if (Value bound = getSlicePart(part); bound && bound.getType() != type)
        return emitOpError("'")
               << part << "' takes " << type << ", the type of '"
               << getByField().getValue() << "'";
    if (!system.canRead(getByComponent()))
      return emitOpError("goes by a field of ")
             << getByComponent() << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
  }
  for (const Trigger &trigger : getTriggers(*this)) {
    // (Brought along by a trigger up a tree, which is checked itself.)
    if (trigger.kind == Trigger::Connected || trigger.onTheWay)
      continue;
    ComponentOp component =
        lookupComponent(symbolTable, *this, trigger.component);
    if (!component)
      return emitOpError("reacts to unknown component ") << trigger.component;
    if (trigger.field && !trigger.field.getValue().empty() &&
        !component.getFieldType(trigger.field))
      return emitOpError("component ")
             << trigger.component << " has no field '"
             << trigger.field.getValue() << "'";
    if (trigger.via) {
      // Another entity's event along a tree: of the ancestor a ref up it
      // binds, of the sibling a ref before or after it binds, or of a
      // child.
      bool before = trigger.where == Trigger::Before;
      bool after = trigger.where == Trigger::After;
      bool down = trigger.where == Trigger::Down;
      StringRef direction =
          down ? "down" : before ? "before" : after ? "after" : "up";
      if (trigger.kind != Trigger::Changed)
        return emitOpError("reacts to ")
               << (down     ? "a child"
                   : before ? "the sibling before"
                   : after  ? "the sibling after"
                            : "an ancestor")
               << " gaining or losing " << trigger.component
               << "; only 'changed' can be '" << direction << "' a tree";
      // (The sibling after is not visited first whichever way the query
      // goes: its events count like the entity's own, the next time.)
      // (Nor is an ancestor along another tree than the query goes
      // along, or along none: its events count the next time too.)
      bool up = trigger.where == Trigger::Up;
      if (!after && !up && getCascade() != trigger.via)
        return emitOpError("reacts to changed ")
               << trigger.component << " " << direction << " " << trigger.via
               << " without 'cascade " << trigger.via
               << "': the other entity is seen to change where it is "
               << "visited first";
      if (down) {
        // (Parents first, a child is visited after the entity: its
        // events count like the entity's own, the next time.)
      } else {
        if (before && isLeavesFirst())
          return emitOpError("reacts to changed ")
                 << trigger.component << " before " << trigger.via
                 << " with 'leaves first': the sibling before is visited "
                 << "first only where parents are";
        bool bound =
            llvm::any_of(getBody().getArgumentTypes(), [&](Type type) {
              return trigger.means(cast<RefType>(type));
            });
        if (!bound)
          return emitOpError("reacts to changed ")
                 << trigger.component << " " << direction << " "
                 << trigger.via << ", but binds no '!ent.ref<"
                 << trigger.component << ", " << direction << " "
                 << trigger.via << ">': the "
                 << (before || after ? "sibling" : "ancestor")
                 << " is the one such a ref leads to";
      }
    }
    if (trigger.logCapacity && *trigger.logCapacity < 0)
      return emitOpError("gives the event log of ")
             << trigger.component << " a negative capacity";
    if (!system.canRead(trigger.component))
      return emitOpError("reacts to ")
             << trigger.component << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
    // An entity that lost the component cannot match a query binding it.
    if (trigger.kind == Trigger::Removed && !trigger.via &&
        llvm::is_contained(getRequired(), trigger.component))
      return emitOpError("reacts to removed ")
             << trigger.component
             << " but requires it; an entity that lost it never matches";
  }
  SmallVector<FlatSymbolRefAttr> filters = getWithout();
  if (auto with = (*this)->getAttr(kWithAttr))
    llvm::append_range(filters, *componentList(with));
  for (auto &group : getAnyGroups())
    llvm::append_range(filters, group);
  for (FlatSymbolRefAttr component : filters) {
    if (!lookupComponent(symbolTable, *this, component))
      return emitOpError("filters by unknown component ") << component;
    if (!system.canRead(component))
      return emitOpError("filters by ")
             << component << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
  }
  // `up @R` and `cascade @R` follow a tree.
  auto verifyTree = [&](FlatSymbolRefAttr name,
                        StringRef what) -> LogicalResult {
    auto relation =
        symbolTable.lookupNearestSymbolFrom<RelationOp>(*this, name);
    if (!relation)
      return emitOpError(what) << " unknown relation " << name;
    if (!relation.getTree())
      return emitOpError(what)
             << " " << name << ", which is not declared a 'tree'";
    if (!system.canRead(name))
      return emitOpError(what)
             << " " << name << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
    return success();
  };
  if (FlatSymbolRefAttr cascade = getCascade())
    if (failed(verifyTree(cascade, "cascades along")))
      return failure();
  for (BlockArgument arg : getBody().getArguments()) {
    auto refType = cast<RefType>(arg.getType());
    FlatSymbolRefAttr component = refType.getComponent();
    if (refType.isUp() &&
        failed(verifyTree(refType.getVia(),
                          refType.getIsBefore()  ? "binds before"
                          : refType.getIsAfter() ? "binds after"
                                                 : "binds up")))
      return failure();
    if (refType.hasPath())
      for (Attribute attr : refType.getPath()) {
        auto step = cast<ArrayAttr>(attr);
        StringRef kind = cast<StringAttr>(step[0]).getValue();
        if (kind != "parent" && kind != "up" && kind != "before" &&
            kind != "after")
          return emitOpError("binds by a path with a step '")
                 << kind << "'; expected 'parent', 'up', 'before' or 'after'";
        if (failed(verifyTree(cast<FlatSymbolRefAttr>(step[1]),
                              "binds by a path up")))
          return failure();
        if ((kind == "before" || kind == "after") &&
            !symbolTable
                 .lookupNearestSymbolFrom<RelationOp>(
                     *this, cast<FlatSymbolRefAttr>(step[1]))
                 .isOrdered())
          return emitOpError("binds by a path with a step '")
                 << kind << "' along " << step[1]
                 << ", whose entities are in no order ('tree ordered by')";
        if ((kind == "up") != (step.size() > 2))
          return emitOpError("binds by a path whose step '")
                 << kind << "' "
                 << (kind == "up" ? "names no component: it leads to the "
                                    "nearest ancestor that has those it "
                                    "names"
                                  : "names components, which only 'up' "
                                    "looks for");
        for (Attribute part : step.getValue().drop_front(2))
          if (!lookupComponent(symbolTable, *this,
                               cast<FlatSymbolRefAttr>(part)))
            return emitOpError("binds by a path that looks for unknown "
                               "component ")
                   << part;
      }
    if ((refType.getIsBefore() || refType.getIsAfter()) &&
        !symbolTable
             .lookupNearestSymbolFrom<RelationOp>(*this, refType.getVia())
             .isOrdered())
      return emitOpError(refType.getIsAfter() ? "binds after "
                                              : "binds before ")
             << refType.getVia()
             << ", whose entities are in no order ('tree ordered by')";
    if (!lookupComponent(symbolTable, *this, component))
      return emitOpError("binds unknown component ") << component;
    if (refType.getIsMutable() && !system.canWrite(component))
      return emitOpError("binds ")
             << component << " mutably but system @" << system.getSymName()
             << " does not declare it in 'writes'";
    if (!system.canRead(component))
      return emitOpError("binds ")
             << component << " but system @" << system.getSymName()
             << " does not declare it in 'reads' or 'writes'";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// GetOp / SetOp
//===----------------------------------------------------------------------===//

LogicalResult GetOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveField(symbolTable, *this, getRef().getType(), getField());
  if (failed(fieldType))
    return failure();
  if (*fieldType != getResult().getType())
    return emitOpError("result type ")
           << getResult().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  return success();
}

LogicalResult TableOp::verify() {
  size_t fields = getFieldNames().size();
  if (fields == 0 || getFieldTypes().size() != fields ||
      getValues().size() != fields)
    return emitOpError("has ")
           << fields << " field names, " << getFieldTypes().size()
           << " types and values for " << getValues().size()
           << " fields; expected as many of each, and at least one";
  size_t rows = 0;
  for (auto [index, column] : llvm::enumerate(getValues())) {
    auto values = dyn_cast<ArrayAttr>(column);
    if (!values || values.empty() || (index && values.size() != rows))
      return emitOpError("has a field without values, or with another "
                         "number of them than the first");
    rows = values.size();
    for (Attribute value : values)
      if (!isa<IntegerAttr, FloatAttr, StringAttr>(value))
        return emitOpError("holds ")
               << value << "; a table's values are numbers as they are "
               << "stored, and the bytes of texts of any length";
  }
  return success();
}

LogicalResult TableAtOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto table =
      symbolTable.lookupNearestSymbolFrom<TableOp>(*this, getTableAttr());
  if (!table)
    return emitOpError("refers to unknown table ") << getTableAttr();
  std::optional<unsigned> field = table.findField(getField());
  if (!field)
    return emitOpError("reads '")
           << getField() << "', which " << getTableAttr() << " has not";
  Type type = cast<TypeAttr>(table.getFieldTypes()[*field]).getValue();
  if (type != getResult().getType())
    return emitOpError("gives ")
           << getResult().getType() << ", but the field is " << type;
  return success();
}

SmallVector<FlatSymbolRefAttr> EachOp::getRequired() {
  SmallVector<FlatSymbolRefAttr> required;
  for (BlockArgument arg :
       getBody().front().getArguments().take_front(getNumRefs()))
    required.push_back(cast<RefType>(arg.getType()).getComponent());
  if (std::optional<ArrayAttr> with = getWith())
    for (Attribute attr : *with)
      required.push_back(cast<FlatSymbolRefAttr>(attr));
  return required;
}

SmallVector<FlatSymbolRefAttr> EachOp::getExcluded() {
  SmallVector<FlatSymbolRefAttr> excluded;
  if (std::optional<ArrayAttr> without = getWithout())
    for (Attribute attr : *without)
      excluded.push_back(cast<FlatSymbolRefAttr>(attr));
  return excluded;
}

LogicalResult EachOp::verify() {
  auto query = (*this)->getParentOfType<QueryOp>();
  // (Or in a function that was given the components, which reads the
  // entities as they are.)
  bool atOnce = !query || query.isTurn();
  bool rows = !query || query.hasBy();
  if (!query && !(*this)->getParentOfType<FunctionOp>())
    return emitOpError("must be inside an 'ent.query': it runs for the "
                       "entity that one visits");
  for (Operation *around = (*this)->getParentOp(); around && around != query;
       around = around->getParentOp())
    if (isa<EachOp, EdgesOp>(around))
      return emitOpError("cannot be nested in '")
             << around->getName() << "'";
  for (Attribute list : {getWithAttr(), getWithoutAttr()})
    if (list)
      for (Attribute attr : cast<ArrayAttr>(list))
        if (!isa<FlatSymbolRefAttr>(attr))
          return emitOpError("'with' and 'without' list components");
  Block &block = getBody().front();
  unsigned refs = getNumRefs();
  if (getRequired().empty())
    return emitOpError("binds or names no component: its entities are told "
                       "by what they have");
  for (BlockArgument arg : block.getArguments().take_front(refs)) {
    auto ref = cast<RefType>(arg.getType());
    if (ref.getIsMutable() || ref.getIsOptional() || ref.isUp() ||
        ref.getIsBefore() || ref.getIsAfter())
      return emitOpError("binds ")
             << ref << "; it only reads the components of its entities";
    for (Operation *user : arg.getUsers())
      if (!isa<GetOp>(user))
        return user->emitOpError("uses a ref of 'ent.each', which is only "
                                 "read ('ent.get')");
    // A field the enclosing query sets of its own entities this would
    // read of others set or not, as the query got to them: only as it
    // was before (`old`).
    // (Turn by turn, they are read as they are then.)
    if (isOld(arg.getArgNumber()) || atOnce)
      continue;
    llvm::SmallPtrSet<Attribute, 4> read;
    for (Operation *user : arg.getUsers())
      read.insert(cast<GetOp>(user).getFieldAttr());
    Operation *sets = nullptr;
    query.walk([&](SetOp set) {
      auto written = dyn_cast<BlockArgument>(set.getRef());
      if (written && written.getOwner() == &query.getBody().front() &&
          cast<RefType>(set.getRef().getType()).getComponent() ==
              ref.getComponent() &&
          read.contains(set.getFieldAttr()))
        sets = set;
    });
    if (sets) {
      InFlightDiagnostic diag = emitError(
          "this 'for' reads '")
          << cast<SetOp>(sets).getFieldAttr().getValue() << "' of '"
          << ref.getComponent().getValue()
          << "' of other entities, which the 'for' around sets of its own: "
          << "some would be set already and some not. Bind it 'old' ('name: "
          << "old " << ref.getComponent().getValue()
          << "') to read what it was before that 'for' started (a copy is "
          << "kept for it), or set another field and copy it over after";
      diag.attachNote(sets->getLoc()) << "set here";
      return diag;
    }
  }
  unsigned given = refs + (getEntity() ? 1 : 0);
  if (block.getNumArguments() != given + getInits().size() ||
      (getEntity() && !isa<EntityType>(block.getArgument(refs).getType())))
    return emitOpError("has a body of ")
           << block.getNumArguments() << " arguments; expected its refs, "
           << (getEntity() ? "the entity, " : "") << "and a value for each "
           << "of its " << getInits().size() << " operands";
  auto terminator = cast<YieldOp>(block.getTerminator());
  if (terminator.getNumOperands() != getInits().size() ||
      getNumResults() != getInits().size())
    return emitOpError("yields ")
           << terminator.getNumOperands() << " values and gives "
           << getNumResults() << "; expected as many as its "
           << getInits().size() << " operands";
  for (unsigned i = 0; i < getInits().size(); ++i) {
    Type type = getInits()[i].getType();
    if (block.getArgument(given + i).getType() != type ||
        terminator.getOperand(i).getType() != type ||
        getResult(i).getType() != type)
      return emitOpError("value #")
             << i << " changes its type on the way round; it is " << type;
  }
  LogicalResult result = success();
  getBody().walk([&](Operation *op) {
    if (failed(result))
      return;
    if (isa<AppendOp>(op) && rows)
      return;
    if (isa<SpawnOp>(op) && !query)
      return;
    if (isa<CombineOp, ConnectOp, AppendOp, SpawnOp, DespawnOp, AddOp,
            RemoveOp>(op)) {
      result = op->emitOpError("cannot be in an 'ent.each': what entities "
                               "there are, and what is connected, changes "
                               "after it");
      return;
    }
    // What is sent or accumulated here is combined right away, once for
    // each entity of the loop: nothing else in the query may see it.
    Operation *seen = nullptr;
    if (atOnce)
      return;
    if (auto apply = dyn_cast<ApplyOp>(op)) {
      query.walk([&](Operation *other) {
        auto touches = [&](Value ref, StringAttr field) {
          return cast<RefType>(ref.getType()).getComponent() ==
                     apply.getComponentAttr() &&
                 field == apply.getFieldAttr();
        };
        if (auto get = dyn_cast<GetOp>(other)) {
          if (touches(get.getRef(), get.getFieldAttr()))
            seen = other;
        } else if (auto set = dyn_cast<SetOp>(other)) {
          if (touches(set.getRef(), set.getFieldAttr()))
            seen = other;
        } else if (auto lookup = dyn_cast<LookupOp>(other)) {
          if (lookup.getComponentAttr() == apply.getComponentAttr() &&
              lookup.getFieldAttr() == apply.getFieldAttr())
            seen = other;
        }
      });
      if (seen) {
        InFlightDiagnostic diag = op->emitError(
            "what a 'for' inside a 'for' sends to a field lands as it "
            "goes, so the 'for' around does not read or set that field ('")
            << apply.getFieldAttr().getValue() << "' of '"
            << apply.getComponentAttr().getValue() << "') too";
        diag.attachNote(seen->getLoc()) << "it does here";
        result = diag;
      }
    } else if (auto accumulate = dyn_cast<AccumulateOp>(op)) {
      query.walk([&](ReadOp read) {
        if (read.getResourceAttr() == accumulate.getResourceAttr() &&
            read.getFieldAttr() == accumulate.getFieldAttr())
          seen = read;
      });
      if (seen) {
        InFlightDiagnostic diag = op->emitError(
            "what a 'for' inside a 'for' accumulates lands as it goes, so "
            "the 'for' around does not read that unique ('")
            << accumulate.getResourceAttr().getValue() << "') too";
        diag.attachNote(seen->getLoc()) << "it does here";
        result = diag;
      }
    }
  });
  return result;
}

LogicalResult SetOp::verify() {
  if (!getRef().getType().getIsMutable())
    return emitOpError("requires a mutable reference, got ")
           << getRef().getType();
  return success();
}

LogicalResult SetOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveField(symbolTable, *this, getRef().getType(), getField());
  if (failed(fieldType))
    return failure();
  if (*fieldType != getValue().getType())
    return emitOpError("value type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  return success();
}

//===----------------------------------------------------------------------===//
// AddOp / RemoveOp
//===----------------------------------------------------------------------===//

/// Check the rules shared by ent.add and ent.remove and return the
/// component: it exists, the system declares it in `writes`, and in every
/// archetype the enclosing query matches the change is possible. A move
/// needs no archetypes in `writes`: whether a change moves entities is a
/// storage decision, and the analysis derives its effect from the storage.
static FailureOr<ComponentOp>
verifyComponentChange(SymbolTableCollection &symbolTable, Operation *op,
                      FlatSymbolRefAttr componentRef, bool add) {
  ComponentOp component = lookupComponent(symbolTable, op, componentRef);
  if (!component)
    return op->emitOpError("references unknown component ") << componentRef;
  auto system = op->getParentOfType<SystemOp>();
  if (!system.canWrite(componentRef))
    return op->emitOpError("changes ")
           << componentRef << " but system @" << system.getSymName()
           << " does not declare it in 'writes'";
  for (ArchetypeOp archetype :
       getMatchedArchetypes(op->getParentOfType<QueryOp>())) {
    // (For a component that is `apart` the archetype is inferred, and it
    // is said there if there can be none.)
    if (component.getApart() ||
        classifyChange(archetype, componentRef, add).kind !=
            ComponentChange::NoTarget)
      continue;
    InFlightDiagnostic diag =
        op->emitOpError(add ? "adds " : "removes ")
        << componentRef << (add ? " to" : " from") << " entities of @"
        << archetype.getSymName()
        << ", but no archetype has exactly the resulting components; "
           "declare one, or make ";
    diag << componentRef << " optional in @" << archetype.getSymName();
    return diag;
  }
  return component;
}

static LogicalResult verifyInsideQuery(Operation *op) {
  if (!op->getParentOfType<QueryOp>())
    return op->emitOpError("must be inside an 'ent.query': it changes the "
                           "entity the query visits");
  return success();
}

LogicalResult AddOp::verify() { return verifyInsideQuery(*this); }

LogicalResult AddOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<ComponentOp> component =
      verifyComponentChange(symbolTable, *this, getComponentAttr(),
                            /*add=*/true);
  if (failed(component))
    return failure();
  ArrayAttr fieldTypes = component->getFieldTypes();
  if (fieldTypes.size() != getValues().size())
    return emitOpError("initialises ")
           << getValues().size() << " fields, but " << getComponentAttr()
           << " has " << fieldTypes.size();
  for (auto [index, value, typeAttr] :
       llvm::enumerate(getValues(), fieldTypes)) {
    Type fieldType = cast<TypeAttr>(typeAttr).getValue();
    if (value.getType() != fieldType)
      return emitOpError("value #")
             << index << " has type " << value.getType() << ", but field '"
             << cast<StringAttr>(component->getFieldNames()[index]).getValue()
             << "' has type " << fieldType;
  }
  return success();
}

LogicalResult RemoveOp::verify() { return verifyInsideQuery(*this); }

LogicalResult RemoveOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  return verifyComponentChange(symbolTable, *this, getComponentAttr(),
                               /*add=*/false);
}

//===----------------------------------------------------------------------===//
// SpawnOp / DespawnOp
//===----------------------------------------------------------------------===//

// `@Archetype(values)`, `(@A, @B)(values)` or `(@A, @B) into @A_B (values)`,
// then `: types` when there are values.
ParseResult SpawnOp::parse(OpAsmParser &parser, OperationState &result) {
  Builder &b = parser.getBuilder();
  FlatSymbolRefAttr archetype;
  if (succeeded(parser.parseOptionalLParen())) {
    SmallVector<Attribute> components;
    if (parser.parseCommaSeparatedList([&]() -> ParseResult {
          FlatSymbolRefAttr component;
          if (parser.parseAttribute(component))
            return failure();
          components.push_back(component);
          return success();
        }) ||
        parser.parseRParen())
      return failure();
    result.addAttribute(getComponentsAttrName(result.name),
                        b.getArrayAttr(components));
    if (succeeded(parser.parseOptionalKeyword("into")) &&
        parser.parseAttribute(archetype))
      return failure();
  } else if (parser.parseAttribute(archetype)) {
    return failure();
  }
  if (archetype)
    result.addAttribute(getArchetypeAttrName(result.name), archetype);
  SmallVector<OpAsmParser::UnresolvedOperand> values;
  SmallVector<Type> types;
  if (parser.parseOperandList(values, OpAsmParser::Delimiter::Paren) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();
  if (succeeded(parser.parseOptionalColon()) && parser.parseTypeList(types))
    return failure();
  if (parser.resolveOperands(values, types, parser.getCurrentLocation(),
                             result.operands))
    return failure();
  result.addTypes(EntityType::get(parser.getContext()));
  return success();
}

void SpawnOp::print(OpAsmPrinter &p) {
  p << " ";
  if (ArrayAttr components = getComponentsAttr()) {
    p << "(";
    llvm::interleaveComma(components, p);
    p << ")";
    if (FlatSymbolRefAttr archetype = getArchetypeAttr())
      p << " into " << archetype << " ";
  } else {
    p << getArchetypeAttr();
  }
  p << "(" << getValues() << ")";
  p.printOptionalAttrDict((*this)->getAttrs(),
                          {getArchetypeAttrName(), getComponentsAttrName()});
  if (!getValues().empty())
    p << " : " << getValues().getTypes();
}

bool SpawnOp::startsWith(FlatSymbolRefAttr component) {
  if (ArrayAttr components = getComponentsAttr())
    return llvm::is_contained(components, component);
  auto archetype = SymbolTable::lookupNearestSymbolFrom<ArchetypeOp>(
      *this, getArchetypeAttr());
  return archetype && archetype.contains(component) &&
         !archetype.isOptional(component);
}

LogicalResult SpawnOp::verify() {
  if (!(*this)->getParentOfType<SystemOp>() &&
      !(*this)->getParentOfType<FunctionOp>())
    return emitOpError("must be inside an 'ent.system', or a function that "
                       "was given its components");
  if (!getArchetypeAttr() && !getComponentsAttr())
    return emitOpError("names neither an archetype nor components");
  if (ArrayAttr components = getComponentsAttr()) {
    if (components.empty())
      return emitOpError("spawns an entity without components");
    llvm::SmallPtrSet<Attribute, 8> seen;
    for (Attribute component : components)
      if (!seen.insert(component).second)
        return emitOpError("lists component ")
               << component << " more than once";
  }
  return success();
}

LogicalResult SpawnOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto system = (*this)->getParentOfType<SystemOp>();
  ArchetypeOp archetype;
  if (FlatSymbolRefAttr name = getArchetypeAttr()) {
    archetype = symbolTable.lookupNearestSymbolFrom<ArchetypeOp>(*this, name);
    if (!archetype)
      return emitOpError("references unknown archetype ") << name;
  }

  // The components whose fields the values initialise, in order.
  SmallVector<FlatSymbolRefAttr> initialised;
  if (ArrayAttr components = getComponentsAttr()) {
    for (Attribute attr : components) {
      auto component = cast<FlatSymbolRefAttr>(attr);
      if (!lookupComponent(symbolTable, *this, component))
        return emitOpError("spawns unknown component ") << component;
      if (!system && !isGiven(*this, component, /*toChange=*/true))
        return emitOpError("spawns ")
               << component << " in a function that was not given it to "
               << "change";
      if (system && !system.canWrite(component))
        return emitOpError("spawns ")
               << component << " but system @" << system.getSymName()
               << " does not declare it in 'writes'";
      initialised.push_back(component);
    }
    // An archetype recorded by inference holds every listed component and
    // requires no other.
    if (archetype) {
      for (FlatSymbolRefAttr component : initialised)
        if (!archetype.contains(component))
          return emitOpError("spawns into ")
                 << getArchetypeAttr() << ", which does not hold "
                 << component;
      for (Attribute attr : archetype.getComponents()) {
        auto component = cast<FlatSymbolRefAttr>(attr);
        if (!archetype.isOptional(component) &&
            !llvm::is_contained(initialised, component))
          return emitOpError("spawns into ")
                 << getArchetypeAttr() << " without its required component "
                 << component;
      }
    }
  } else {
    if (system && !system.canWrite(getArchetypeAttr()))
      return emitOpError("spawns into ")
             << getArchetypeAttr() << " but system @" << system.getSymName()
             << " does not declare it in 'writes'";
    for (Attribute attr : archetype.getComponents())
      if (!archetype.isOptional(cast<FlatSymbolRefAttr>(attr)))
        initialised.push_back(cast<FlatSymbolRefAttr>(attr));
  }

  // Every field of every initialised component, in order.
  SmallVector<std::pair<std::string, Type>> fields;
  for (FlatSymbolRefAttr ref : initialised) {
    ComponentOp component = lookupComponent(symbolTable, *this, ref);
    for (auto [name, type] :
         llvm::zip(component.getFieldNames(), component.getFieldTypes()))
      fields.push_back({(ref.getValue() + "." +
                         cast<StringAttr>(name).getValue())
                            .str(),
                        cast<TypeAttr>(type).getValue()});
  }
  if (fields.size() != getValues().size()) {
    InFlightDiagnostic diag = emitOpError("initialises ")
                              << getValues().size() << " fields, but ";
    if (getComponentsAttr())
      diag << "its components have " << fields.size();
    else
      diag << "the non-optional components of " << getArchetypeAttr()
           << " have " << fields.size();
    return diag;
  }
  for (auto [index, value, field] : llvm::enumerate(getValues(), fields))
    if (value.getType() != field.second)
      return emitOpError("value #")
             << index << " has type " << value.getType() << ", but field "
             << field.first << " has type " << field.second;
  return success();
}

LogicalResult LookupOp::verify() {
  if (!(*this)->getParentOfType<SystemOp>() &&
      !(*this)->getParentOfType<FunctionOp>())
    return emitOpError("must be inside an 'ent.system', or a function that "
                       "was given the component");
  return success();
}

LogicalResult LookupOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  ComponentOp component =
      lookupComponent(symbolTable, *this, getComponentAttr());
  if (!component)
    return emitOpError("references unknown component ") << getComponentAttr();
  Type fieldType = component.getFieldType(getField());
  if (!fieldType)
    return emitOpError("component ")
           << getComponentAttr() << " has no field '" << getField() << "'";
  if (fieldType != getValue().getType())
    return emitOpError("result type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << fieldType;
  auto system = (*this)->getParentOfType<SystemOp>();
  if (!system) {
    if (!isGiven(*this, getComponentAttr(), /*toChange=*/false))
      return emitOpError("looks up ")
             << getComponentAttr()
             << " in a function that was not given it";
    return success();
  }
  if (!system.canRead(getComponentAttr()))
    return emitOpError("looks up ")
           << getComponentAttr() << " but system @" << system.getSymName()
           << " does not declare it in 'reads' or 'writes'";

  // Within a query, the looked-up field must not change: other entities'
  // values would be old or new depending on iteration order.
  auto query = (*this)->getParentOfType<QueryOp>();
  // (Turn by turn, it is read as it is then.)
  if (!query || query.isTurn())
    return success();
  // Unless the query has been there: it cascades along a tree, and the
  // entity is the other end of one of the tree's edges that it visits,
  // the children of the visited entity where they come first, or its
  // parent where that does.
  bool visitedBefore = false;
  if (auto other = dyn_cast<BlockArgument>(getEntity()))
    if (auto edges = dyn_cast<EdgesOp>(other.getOwner()->getParentOp()))
      visitedBefore = other.getArgNumber() == 1 &&
                      query.getCascade() == edges.getRelationAttr() &&
                      edges.isOut() != query.isLeavesFirst();
  Operation *writer = nullptr;
  query.walk([&](Operation *op) {
    if (auto set = dyn_cast<SetOp>(op)) {
      if (!visitedBefore &&
          cast<RefType>(set.getRef().getType()).getComponent() ==
              getComponentAttr() &&
          set.getField() == getField())
        writer = op;
    } else if (isa<AddOp, RemoveOp>(op) &&
               op->getAttr("component") == getComponentAttr()) {
      writer = op;
    }
  });
  if (writer) {
    InFlightDiagnostic diag = emitOpError("looks up ")
                              << getComponentAttr() << " \"" << getField()
                              << "\" of other entities in a query that "
                                 "changes it; which entities see the old "
                                 "value would depend on iteration order";
    diag.attachNote(writer->getLoc()) << "changed here";
    return diag;
  }
  return success();
}

LogicalResult CombineOp::verify() {
  RefType ref = getRef().getType();
  auto arg = dyn_cast<BlockArgument>(getRef());
  auto query = arg ? dyn_cast<QueryOp>(arg.getOwner()->getParentOp())
                   : QueryOp();
  if (!ref.isUp() || ref.getIsBefore() || ref.getIsAfter() || !query)
    return emitOpError("combines through ")
           << ref << "; only a ref up a relation, bound by the query, leads "
           << "to another entity";
  if (!ref.getIsMutable())
    return emitOpError("requires a mutable reference, got ") << ref;
  if (getRule() != "add" && getRule() != "min" && getRule() != "max")
    return emitOpError("has unknown rule '")
           << getRule() << "'; expected 'add', 'min' or 'max'";
  // Without an order, the values would have to wait for the query's end.
  if (query.getCascade() != ref.getVia())
    return emitOpError("combines into an ancestor up ")
           << ref.getVia() << " in a query that does not cascade along it, "
           << "which is not supported yet";
  if ((*this)->getParentOfType<EdgesOp>())
    return emitOpError("inside 'ent.edges' is not supported yet");

  // What this depth sends must not be seen by this depth.
  Operation *reader = nullptr;
  CombineOp other;
  query.walk([&](Operation *op) {
    if (auto get = dyn_cast<GetOp>(op)) {
      RefType read = get.getRef().getType();
      if (read.isUp() && read.getComponent() == ref.getComponent() &&
          get.getField() == getField())
        reader = op;
    } else if (auto lookup = dyn_cast<LookupOp>(op)) {
      if (lookup.getComponentAttr() == ref.getComponent() &&
          lookup.getField() == getField())
        reader = op;
    } else if (auto combine = dyn_cast<CombineOp>(op)) {
      if (!other && combine.getRef().getType().getComponent() ==
                        ref.getComponent() &&
          combine.getField() == getField() && combine.getRule() != getRule())
        other = combine;
    }
  });
  if (reader) {
    InFlightDiagnostic diag =
        emitOpError("combines into ")
        << ref.getComponent() << " \"" << getField()
        << "\" of an ancestor in a query that reads it of other entities; "
           "which values those see would depend on the order";
    diag.attachNote(reader->getLoc()) << "read here";
    return diag;
  }
  if (other) {
    InFlightDiagnostic diag =
        emitOpError("combines ")
        << ref.getComponent() << " \"" << getField() << "\" with '"
        << getRule() << "', but the query also combines it with '"
        << other.getRule() << "'; the result would depend on the order";
    diag.attachNote(other.getLoc()) << "other rule here";
    return diag;
  }
  return success();
}

LogicalResult CombineOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveField(symbolTable, *this, getRef().getType(), getField());
  if (failed(fieldType))
    return failure();
  if (*fieldType != getValue().getType())
    return emitOpError("value type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  if ((!isa<FloatType>(*fieldType) && !fieldType->isIntOrIndex()) ||
      fieldType->isInteger(1))
    return emitOpError("cannot combine field '")
           << getField() << "' of type " << *fieldType
           << "; only integers and floats can";
  auto system = (*this)->getParentOfType<SystemOp>();
  FlatSymbolRefAttr component = getRef().getType().getComponent();
  if (!system.canWrite(component))
    return emitOpError("combines into ")
           << component << " but system @" << system.getSymName()
           << " does not declare it in 'writes'";
  return success();
}

/// Checks shared by ent.apply and ent.accumulate: inside a query, and a
/// known rule.
static LogicalResult verifyCombining(Operation *op, StringRef rule) {
  auto query = op->getParentOfType<QueryOp>();
  // (In a function that was given the component: where it stands.)
  if (!query && isa<ApplyOp>(op) && op->getParentOfType<FunctionOp>()) {
    if (rule != "set" && rule != "add" && rule != "min" && rule != "max")
      return op->emitOpError("has unknown rule '")
             << rule << "'; expected 'set', 'add', 'min' or 'max'";
    return success();
  }
  if (!query)
    return op->emitOpError("must be inside an 'ent.query': its values are "
                           "combined when the query ends");
  // (Turn by turn, a value lands where it is sent: wherever, and with the
  // last one staying where they are set.)
  if (query.isTurn()) {
    if (rule != "set" && rule != "add" && rule != "min" && rule != "max")
      return op->emitOpError("has unknown rule '")
             << rule << "'; expected 'set', 'add', 'min' or 'max'";
    return success();
  }
  // (In a loop of the body it runs once for each turn of that, and what
  // it sends lands in the order of the turns: the lowering says where
  // that cannot be. Not in a loop inside ent.edges, whose buffer has one
  // slot per edge.)
  // (An accumulate in ent.edges is one from a loop of the body: it goes
  // where those go, in the order of the rows and their edges.)
  for (Operation *parent = op->getParentOp(); parent != query;
       parent = parent->getParentOp())
    if (isa<LoopLikeOpInterface>(parent) && isa<ApplyOp>(op) &&
        op->getParentOfType<EdgesOp>())
      return op->emitOpError("must not be inside a loop ('")
             << parent->getName()
             << "') in 'ent.edges': it may run at most once per edge";
  // (The last value sent, for a resource only: an entity's field is set
  // by the entity itself.)
  if (rule == "set" && isa<AccumulateOp>(op))
    return success();
  if (rule != "add" && rule != "min" && rule != "max")
    return op->emitOpError("has unknown rule '")
           << rule << "'; expected 'add', 'min' or 'max'";
  return success();
}

/// Whether `type` can be combined: an integer other than i1, or a float.
static bool isCombinable(Type type) {
  return (isa<FloatType>(type) || type.isIntOrIndex()) && !type.isInteger(1);
}

LogicalResult ApplyOp::verify() { return verifyCombining(*this, getRule()); }

LogicalResult ApplyOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  ComponentOp component =
      lookupComponent(symbolTable, *this, getComponentAttr());
  if (!component)
    return emitOpError("references unknown component ") << getComponentAttr();
  Type fieldType = component.getFieldType(getField());
  if (!fieldType)
    return emitOpError("component ")
           << getComponentAttr() << " has no field '" << getField() << "'";
  if (fieldType != getValue().getType())
    return emitOpError("value type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << fieldType;
  bool set = getRule() == "set";
  if (set && !isCombinable(fieldType) && !fieldType.isInteger(1) &&
      !isa<EnumType, EntityType>(fieldType))
    return emitOpError("cannot set field '")
           << getField() << "' of type " << fieldType
           << "; only integers, floats, enums and entities are set";
  if (!set && !isa<FloatType>(fieldType) && !fieldType.isIntOrIndex())
    return emitOpError("cannot combine field '")
           << getField() << "' of type " << fieldType
           << "; only integers and floats can";
  if (!set && fieldType.isInteger(1))
    return emitOpError("cannot combine field '")
           << getField() << "' of type i1; only integers and floats can";
  auto system = (*this)->getParentOfType<SystemOp>();
  if (!system) {
    if (!isGiven(*this, getComponentAttr(), /*toChange=*/true))
      return emitOpError("applies to ")
             << getComponentAttr()
             << " in a function that was not given it to change";
    return success();
  }
  if (!system.canWrite(getComponentAttr()))
    return emitOpError("applies to ")
           << getComponentAttr() << " but system @" << system.getSymName()
           << " does not declare it in 'writes'";

  // One rule per field and query: mixed rules would not commute.
  ApplyOp other;
  if (isInTurn(*this))
    return success();
  (*this)->getParentOfType<QueryOp>().walk([&](ApplyOp apply) {
    if (!other && apply.getComponentAttr() == getComponentAttr() &&
        apply.getField() == getField() && apply.getRule() != getRule())
      other = apply;
  });
  if (other) {
    InFlightDiagnostic diag =
        emitOpError("combines ")
        << getComponentAttr() << " \"" << getField() << "\" with '"
        << getRule() << "', but the query also combines it with '"
        << other.getRule() << "'; the result would depend on the order";
    diag.attachNote(other.getLoc()) << "other rule here";
    return diag;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// EdgesOp / ConnectOp / DisconnectOp
//===----------------------------------------------------------------------===//

// ent.edges @R out|in (%e: !ent.ref<@R[, mut]>, %other: !ent.entity
//                      [, %carried: T ...]) [iter(%init : T, ...)] { }
ParseResult EdgesOp::parse(OpAsmParser &parser, OperationState &result) {
  FlatSymbolRefAttr relation;
  StringRef direction;
  if (parser.parseAttribute(relation) || parser.parseKeyword(&direction))
    return failure();
  Builder &b = parser.getBuilder();
  result.addAttribute(getRelationAttrName(result.name), relation);
  result.addAttribute(getDirectionAttrName(result.name),
                      b.getStringAttr(direction));
  // (What keeps some of the edges, then the values that go round, after
  // the block's arguments.)
  int32_t slices = 0, inits = 0;
  auto parseInits = [&]() -> ParseResult {
    if (succeeded(parser.parseOptionalKeyword("slice"))) {
      SmallVector<OpAsmParser::UnresolvedOperand> parts;
      SmallVector<Type> types;
      if (parser.parseLParen() || parser.parseOperandList(parts) ||
          parser.parseColonTypeList(types) || parser.parseRParen() ||
          parser.resolveOperands(parts, types, parser.getCurrentLocation(),
                                 result.operands))
        return failure();
      slices = parts.size();
    }
    if (failed(parser.parseOptionalKeyword("iter")))
      return success();
    SmallVector<OpAsmParser::UnresolvedOperand> values;
    SmallVector<Type> types;
    if (parser.parseLParen() || parser.parseOperandList(values) ||
        parser.parseColonTypeList(types) || parser.parseRParen() ||
        parser.resolveOperands(values, types, parser.getCurrentLocation(),
                               result.operands))
      return failure();
    inits = values.size();
    result.addTypes(types);
    return success();
  };
  if (failed(parseArgsAndBody<EdgesOp>(parser, result, parseInits)))
    return failure();
  result.addAttribute(
      EdgesOp::getOperandSegmentSizesAttrName(result.name),
      parser.getBuilder().getDenseI32ArrayAttr({slices, inits}));
  return success();
}

Value EdgesOp::getSlicePart(StringRef part) {
  auto parts = (*this)->getAttrOfType<ArrayAttr>(QueryOp::kSliceAttr);
  if (!parts)
    return Value();
  for (auto [name, value] : llvm::zip(parts, getSlice()))
    if (cast<StringAttr>(name).getValue() == part)
      return value;
  return Value();
}

void EdgesOp::print(OpAsmPrinter &p) {
  p << " " << getRelationAttr() << " " << getDirection() << " ";
  printArgs(p, getBody());
  if (!getSlice().empty()) {
    p << " slice(" << getSlice() << " : ";
    llvm::interleaveComma(getSlice().getTypes(), p);
    p << ")";
  }
  if (!getInits().empty()) {
    p << " iter(" << getInits() << " : ";
    llvm::interleaveComma(getInits().getTypes(), p);
    p << ")";
  }
  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(), {getRelationAttrName(), getDirectionAttrName(),
                            getOperandSegmentSizesAttrName()});
  if (getInits().empty()) {
    printBody(p, getBody());
  } else {
    p << " ";
    p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/true);
  }
}

LogicalResult EdgesOp::verify() {
  auto parts = (*this)->getAttrOfType<ArrayAttr>(QueryOp::kSliceAttr);
  if ((parts ? parts.size() : 0) != getSlice().size())
    return emitOpError("names each of its slice operands in '")
           << QueryOp::kSliceAttr << "'";
  for (auto [name, value] : llvm::zip(
           parts ? parts.getValue() : ArrayRef<Attribute>(), getSlice())) {
    StringRef part = cast<StringAttr>(name).getValue();
    if (part == "other") {
      if (!isa<EntityType>(value.getType()))
        return emitOpError("'other' is an !ent.entity");
      continue;
    }
    if (part != "from" && part != "to" && part != "first" && part != "last")
      return emitOpError("a slice is 'from', 'to', 'first', 'last' or "
                         "'other', not '")
             << part << "'";
    if (!getOrderFieldAttr())
      return emitOpError("'") << part
                              << "' is a slice of an order: it needs "
                                 "'order_field'";
  }
  if (getSlicePart("first") && getSlicePart("last"))
    return emitOpError("'first' or 'last': one of them");
  if (getDirection() != "out" && getDirection() != "in")
    return emitOpError("direction must be 'out' or 'in', got '")
           << getDirection() << "'";
  if (!(*this)->getParentOfType<QueryOp>())
    return emitOpError("must be inside an 'ent.query': it visits the edges "
                       "of the entity the query visits");
  if ((*this)->getParentOfType<EdgesOp>())
    return emitOpError("cannot be nested in another 'ent.edges'");
  // In a loop only where it sends nothing to the other ends and changes
  // no edge: what it sends waits in a place per edge, once.
  bool sends = false;
  getBody().walk([&](Operation *op) {
    sends |= isa<ApplyOp, ConnectOp, DisconnectOp>(op) ||
             (isa<SetOp>(op) &&
              cast<SetOp>(op).getRef() == getBody().getArgument(0));
  });
  for (Operation *parent = (*this)->getParentOp(); !isa<QueryOp>(parent);
       parent = parent->getParentOp())
    if (sends && isa<LoopLikeOpInterface>(parent))
      return emitOpError("must not be inside a loop ('")
             << parent->getName() << "')";
  Block &body = getBody().front();
  auto ref = body.getNumArguments() == 2 + getInits().size()
                 ? dyn_cast<RefType>(body.getArgument(0).getType())
                 : RefType();
  if (!ref || !isa<EntityType>(body.getArgument(1).getType()))
    return emitOpError("must take an !ent.ref to the relation and the "
                       "!ent.entity at the other end, then a value for "
                       "each that goes round");
  for (auto [init, arg, result] :
       llvm::zip(getInits(), body.getArguments().drop_front(2), getResults()))
    if (init.getType() != arg.getType() || init.getType() != result.getType())
      return emitOpError("a value that goes round has one type: ")
             << init.getType() << ", " << arg.getType() << ", "
             << result.getType();
  if (getResults().size() != getInits().size())
    return emitOpError("gives as many values as go round");
  auto yield = cast<YieldOp>(body.getTerminator());
  if (yield.getResults().getTypes() != getResults().getTypes())
    return emitOpError("yields the values that go round");
  if (ref.getComponent() != getRelationAttr())
    return emitOpError("ref names ")
           << ref.getComponent() << ", but the loop visits "
           << getRelationAttr();
  for (Operation *user : body.getArgument(0).getUsers())
    if (!isa<GetOp, SetOp>(user))
      return user->emitOpError("uses the edge reference; it may only be "
                               "used by 'ent.get' and 'ent.set'");
  return success();
}

LogicalResult EdgesOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto relationOp =
      symbolTable.lookupNearestSymbolFrom<RelationOp>(*this, getRelationAttr());
  if (!relationOp)
    return emitOpError("visits unknown relation ") << getRelationAttr();
  auto system = (*this)->getParentOfType<SystemOp>();
  // (In an order: not along a tree, nor on the GPU, yet; and not to a
  // given other end there, where an index finds it.)
  if (getOrderFieldAttr() && relationOp.getTree())
    return emitOpError("goes along the tree ")
           << getRelationAttr() << " in an order: not along a tree yet";
  bool byEnds = false;
  if (auto ordered = relationOp->getAttrOfType<ArrayAttr>("ordered_by"))
    byEnds = llvm::any_of(ordered, [](Attribute a) {
      return cast<StringAttr>(a).getValue() == "source";
    });
  if (system && system.getGpu() &&
      (getOrderFieldAttr() || (getSlicePart("other") && byEnds)))
    return emitOpError("goes in an order, or to a given entity by an index, "
                       "in a 'gpu' system: not on the GPU yet");
  bool mut = cast<RefType>(getBody().getArgument(0).getType()).getIsMutable();
  if (mut && !system.canWrite(getRelationAttr()))
    return emitOpError("writes the edges of ")
           << getRelationAttr() << " but system @" << system.getSymName()
           << " does not declare it in 'writes'";
  if (!system.canRead(getRelationAttr()))
    return emitOpError("visits the edges of ")
           << getRelationAttr() << " but system @" << system.getSymName()
           << " does not declare it in 'reads' or 'writes'";
  // Both ways in one query: an edge would be visited by its source and its
  // target, from different entities' iterations.
  EdgesOp other;
  (*this)->getParentOfType<QueryOp>().walk([&](EdgesOp edges) {
    if (!other && edges.getRelationAttr() == getRelationAttr() &&
        edges.getDirection() != getDirection())
      other = edges;
  });
  if (other) {
    bool otherMut =
        cast<RefType>(other.getBody().getArgument(0).getType()).getIsMutable();
    if (mut || otherMut) {
      InFlightDiagnostic diag =
          emitOpError("visits ")
          << getRelationAttr()
          << " both ways in one query and one loop writes the edges; an "
             "edge would be visited from both its ends";
      diag.attachNote(other.getLoc()) << "other loop here";
      return diag;
    }
  }
  return success();
}

LogicalResult ConnectOp::verify() {
  // (In a query it may stand in a loop of the body and in ent.edges: its
  // edges are added when the query ends, in the order they were
  // connected in.)
  if (!(*this)->getParentOfType<QueryOp>() &&
      !(*this)->getParentOfType<SystemOp>())
    return emitOpError("must be inside an 'ent.system'");
  return success();
}

LogicalResult ConnectOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto relation =
      symbolTable.lookupNearestSymbolFrom<RelationOp>(*this, getRelationAttr());
  if (!relation)
    return emitOpError("connects unknown relation ") << getRelationAttr();
  ArrayAttr fieldTypes = relation.getFieldTypes();
  if (fieldTypes.size() != getValues().size())
    return emitOpError("initialises ")
           << getValues().size() << " fields, but " << getRelationAttr()
           << " has " << fieldTypes.size();
  for (auto [index, value, typeAttr] :
       llvm::enumerate(getValues(), fieldTypes))
    if (value.getType() != cast<TypeAttr>(typeAttr).getValue())
      return emitOpError("value #")
             << index << " has type " << value.getType() << ", but field '"
             << cast<StringAttr>(relation.getFieldNames()[index]).getValue()
             << "' has type " << cast<TypeAttr>(typeAttr).getValue();
  auto system = (*this)->getParentOfType<SystemOp>();
  if (!system.canWrite(getRelationAttr()))
    return emitOpError("connects ")
           << getRelationAttr() << " but system @" << system.getSymName()
           << " does not declare it in 'writes'";
  return success();
}

LogicalResult DisconnectOp::verify() {
  auto edges = (*this)->getParentOfType<EdgesOp>();
  if (!edges)
    return emitOpError("must be inside an 'ent.edges': it removes the edge "
                       "the loop visits");
  auto system = (*this)->getParentOfType<SystemOp>();
  if (!system.canWrite(edges.getRelationAttr()))
    return emitOpError("disconnects ")
           << edges.getRelationAttr() << " but system @"
           << system.getSymName() << " does not declare it in 'writes'";
  return success();
}

LogicalResult DespawnOp::verify() { return verifyInsideQuery(*this); }

LogicalResult EntityOp::verify() { return verifyInsideQuery(*this); }

LogicalResult HasOp::verify() { return verifyInsideQuery(*this); }

LogicalResult HasOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (!lookupComponent(symbolTable, *this, getComponentAttr()))
    return emitOpError("references unknown component ") << getComponentAttr();
  auto system = (*this)->getParentOfType<SystemOp>();
  if (!system.canRead(getComponentAttr()))
    return emitOpError("tests for ")
           << getComponentAttr() << " but system @" << system.getSymName()
           << " does not declare it in 'reads' or 'writes'";
  return success();
}

LogicalResult DespawnOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto system = (*this)->getParentOfType<SystemOp>();
  auto query = (*this)->getParentOfType<QueryOp>();
  for (ArchetypeOp archetype : getMatchedArchetypes(query)) {
    // An inferred archetype has no name a contract could list: the query's
    // required components stand for it.
    if (archetype.getInferred()) {
      for (FlatSymbolRefAttr component : query.getRequired()) {
        if (!system.canWrite(component))
          return emitOpError("despawns entities with ")
                 << component << " but system @" << system.getSymName()
                 << " does not declare it in 'writes'";
      }
      continue;
    }
    auto ref = FlatSymbolRefAttr::get(archetype.getSymNameAttr());
    if (!system.canWrite(ref))
      return emitOpError("despawns entities of ")
             << ref << " but system @" << system.getSymName()
             << " does not declare it in 'writes'";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// ReadOp / WriteOp
//===----------------------------------------------------------------------===//

/// Resolve the resource field that a read/write names, check that the
/// enclosing system declares the access, and return the field's type.
static FailureOr<Type> resolveResourceField(SymbolTableCollection &symbolTable,
                                            Operation *op,
                                            FlatSymbolRefAttr resource,
                                            StringRef field, bool write) {
  auto resourceOp =
      symbolTable.lookupNearestSymbolFrom<ResourceOp>(op, resource);
  if (!resourceOp)
    return op->emitOpError("references unknown resource ") << resource;
  Type fieldType = resourceOp.getFieldType(field);
  if (!fieldType)
    return op->emitOpError("resource ")
           << resource << " has no field '" << field << "'";
  auto system = op->getParentOfType<SystemOp>();
  if (!system) // a condition, which has no contract
    return fieldType;
  if (write && !system.canWrite(resource))
    return op->emitOpError("writes ")
           << resource << " but system @" << system.getSymName()
           << " does not declare it in 'writes'";
  if (!system.canRead(resource))
    return op->emitOpError("reads ")
           << resource << " but system @" << system.getSymName()
           << " does not declare it in 'reads' or 'writes'";
  return fieldType;
}

LogicalResult ReadOp::verify() {
  // (The region of the schedule it is in, also from inside an `scf.if` in
  // a schedule's condition.)
  Region *region = (*this)->getParentRegion();
  while (region->getParentOp() && !isa<ScheduleOp>(region->getParentOp()) &&
         region->getParentOp()->getParentRegion())
    region = region->getParentOp()->getParentRegion();
  auto schedule = dyn_cast<ScheduleOp>(region->getParentOp());
  if (!(*this)->getParentOfType<SystemOp>() &&
      !(*this)->getParentOfType<RunOp>() &&
      !(*this)->getParentOfType<MainOp>() &&
      !(schedule && region == &schedule.getCondition()))
    return emitOpError("must be inside an 'ent.system', a condition or "
                       "'ent.main'");
  return success();
}

LogicalResult ReadOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveResourceField(symbolTable, *this, getResourceAttr(), getField(),
                           /*write=*/false);
  if (failed(fieldType))
    return failure();
  if (*fieldType != getResult().getType())
    return emitOpError("result type ")
           << getResult().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  return success();
}

LogicalResult WriteOp::verify() {
  if (!(*this)->getParentOfType<SystemOp>())
    return emitOpError("must be inside an 'ent.system'");
  if ((*this)->getParentOfType<QueryOp>() && !isInTurn(*this))
    return emitOpError("cannot write a resource inside 'ent.query': every "
                       "entity would write the same field, which makes the "
                       "entities depend on each other; write it at system "
                       "level, or combine values with 'ent.accumulate'");
  return success();
}

LogicalResult WriteOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveResourceField(symbolTable, *this, getResourceAttr(), getField(),
                           /*write=*/true);
  if (failed(fieldType))
    return failure();
  if (*fieldType != getValue().getType())
    return emitOpError("value type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  return success();
}

//===----------------------------------------------------------------------===//
// RunOp
//===----------------------------------------------------------------------===//

LogicalResult AccumulateOp::verify() {
  return verifyCombining(*this, getRule());
}

LogicalResult
AccumulateOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveResourceField(symbolTable, *this, getResourceAttr(), getField(),
                           /*write=*/true);
  if (failed(fieldType))
    return failure();
  if (*fieldType != getValue().getType())
    return emitOpError("value type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  bool settable = isCombinable(*fieldType) || fieldType->isInteger(1) ||
                  isa<EnumType, EntityType>(*fieldType);
  if (getRule() == "set" ? !settable : !isCombinable(*fieldType))
    return emitOpError("cannot combine field '")
           << getField() << "' of type " << *fieldType
           << (getRule() == "set"
                   ? "; only integers, floats, enums and entities are set"
                   : "; only integers (not i1) and floats can");
  // One rule per field and query: mixed rules would not commute.
  AccumulateOp other;
  if (isInTurn(*this))
    return success();
  (*this)->getParentOfType<QueryOp>().walk([&](AccumulateOp accumulate) {
    if (!other && accumulate.getResourceAttr() == getResourceAttr() &&
        accumulate.getField() == getField() &&
        accumulate.getRule() != getRule())
      other = accumulate;
  });
  if (other) {
    InFlightDiagnostic diag =
        emitOpError("combines ")
        << getResourceAttr() << " \"" << getField() << "\" with '"
        << getRule() << "', but the query also combines it with '"
        << other.getRule() << "'; the result would depend on the order";
    diag.attachNote(other.getLoc()) << "other rule here";
    return diag;
  }
  return success();
}

LogicalResult RunningOp::verify() {
  auto query = (*this)->getParentOfType<QueryOp>();
  if (!query)
    return emitOpError("must be inside an 'ent.query': it gives what the "
                       "entities before this one sent");
  if (query.isTurn())
    return emitOpError("is in a query whose entities take turns, where a "
                       "unique is read and written as it is: no running sum "
                       "is needed");
  // (A query that reacts to changes runs it for the entities it visits
  // in the order of their rows, as a scan would: see LowerToLoops'
  // kRowOrderedAttr.)
  if (query.getCascade() || query.hasBy())
    return emitOpError("is in a query that goes along a tree or by a "
                       "field: a running sum goes by the order of the "
                       "archetypes and their rows");
  for (Operation *parent = (*this)->getParentOp(); parent != query;
       parent = parent->getParentOp())
    if (isa<LoopLikeOpInterface, EachOp, EdgesOp>(parent))
      return emitOpError("must not be inside a loop of the query's body "
                         "('")
             << parent->getName()
             << "'): it is one value for each entity, in their order";
  StringRef rule = getRule();
  if (rule != "add" && rule != "min" && rule != "max")
    return emitOpError("has unknown rule '")
           << rule << "'; expected 'add', 'min' or 'max'";
  auto whole = dyn_cast<IntegerType>(getValue().getType());
  if (!whole || whole.getWidth() == 1)
    return emitOpError("sums ")
           << getValue().getType()
           << ": a running sum is of whole numbers, which come to the same "
              "however they are grouped (in parallel, in slices)";
  return success();
}

LogicalResult RunningOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  FailureOr<Type> fieldType =
      resolveResourceField(symbolTable, *this, getResourceAttr(), getField(),
                           /*write=*/true);
  if (failed(fieldType))
    return failure();
  if (*fieldType != getValue().getType())
    return emitOpError("value type ")
           << getValue().getType() << " does not match field '" << getField()
           << "' of type " << *fieldType;
  // What the field comes to is said by this op alone, in the query.
  Operation *other = nullptr;
  (*this)->getParentOfType<QueryOp>().walk([&](Operation *op) {
    if (op == getOperation() || other)
      return;
    if (auto read = dyn_cast<ReadOp>(op);
        read && read.getResourceAttr() == getResourceAttr() &&
        read.getField() == getField())
      other = op;
    if (auto accumulate = dyn_cast<AccumulateOp>(op);
        accumulate && accumulate.getResourceAttr() == getResourceAttr() &&
        accumulate.getField() == getField())
      other = op;
    if (auto running = dyn_cast<RunningOp>(op);
        running && running.getResourceAttr() == getResourceAttr() &&
        running.getField() == getField())
      other = op;
  });
  if (other) {
    InFlightDiagnostic diag =
        emitOpError("sums into ")
        << getResourceAttr() << " \"" << getField()
        << "\", which the query also reads or accumulates into: the running "
           "sum is the one thing that sees it, and says what it comes to";
    diag.attachNote(other->getLoc()) << "also here";
    return diag;
  }
  return success();
}

LogicalResult RunOp::verify() {
  Region &condition = getCondition();
  if (!condition.empty() && condition.front().getNumArguments() != 0)
    return emitOpError("condition takes no arguments; it uses the "
                       "schedule's parameters directly");
  return verifyCondition(*this, condition);
}

LogicalResult RunOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *callee =
      symbolTable.lookupNearestSymbolFrom(*this, getSystemAttr());
  SmallVector<Type> params;
  if (auto system = dyn_cast_or_null<SystemOp>(callee))
    llvm::append_range(params, system.getBody().getArgumentTypes());
  else if (auto external = dyn_cast_or_null<ExternOp>(callee))
    llvm::append_range(params, external.getParams().getAsValueRange<TypeAttr>());
  else
    return emitOpError("references unknown system ") << getSystemAttr();

  if (TypeRange(params) != getArgs().getTypes())
    return emitOpError("argument types (")
           << getArgs().getTypes() << ") do not match the parameters ("
           << params << ") of system " << getSystemAttr();
  return success();
}
