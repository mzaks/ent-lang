#ifndef ENT_LSP_LOCALS_H
#define ENT_LSP_LOCALS_H

#include "Completion.h"
#include "Ent/Import.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::ent::completion {

/// All offsets refer to one revision of the main file. No pointers to its
/// storage survive a didChange. The same binding identity drives navigation,
/// hover and all edits of a rename.
struct Local {
  std::string name, type;
  size_t definition, start, end;
  std::vector<size_t> uses;
};

/// Visit identifiers inside interpolations with the same rules as locals.
template <typename Visitor>
void walkTokens(llvm::StringRef source, Visitor visit) {
  Lexer lexer(source);
  Token previous, next = lexer.next();
  while (next.kind != Token::Eof) {
    Token token = next;
    next = lexer.next();
    visit(token, previous, next);
    // Follow the importer's interpolation rules. Escaped braces and
    // ordinary text are never references.
    if (token.kind == Token::String) {
      auto rest = token.spelling.drop_front().drop_back();
      while (!rest.empty()) {
        if (rest.consume_front("\\")) {
          if (!rest.empty())
            rest = rest.drop_front();
        } else if (rest.consume_front("{")) {
          auto [expr, tail] = rest.split('}');
          Lexer inner(expr);
          Token prior, item = inner.next();
          while (item.kind != Token::Eof) {
            Token following = inner.next();
            visit(item, prior, following);
            prior = item;
            item = following;
          }
          rest = tail;
        } else {
          rest = rest.drop_front();
        }
      }
    }
    previous = token;
  }
}

class Locals {
  std::map<size_t, Local> definitions;
  std::map<size_t, size_t> targets;
  llvm::StringMap<std::vector<size_t>> occurrences;

public:
  void build(llvm::StringRef text, const SourceTypes &types) {
    definitions.clear();
    targets.clear();
    occurrences.clear();
    llvm::StringMap<std::vector<size_t>> byName;
    Context scan(text, [&](Binding binding, size_t start, size_t end) {
      if (binding.name.empty())
        return;
      size_t offset = binding.name.begin() - text.begin();
      auto type = binding.type.str();
      auto known = types.bindings.find(offset);
      if (known != types.bindings.end()) {
        type = known->second.type;
        start = std::max(start, known->second.visibleFrom);
      }
      start = std::max(start, offset + binding.name.size());
      definitions[offset] = {
          binding.name.str(), type, offset, start, end, {offset}};
      byName[binding.name].push_back(offset);
      targets[offset] = offset;
    });
    auto visit = [&](Token token, Token previous, Token next) {
      if (token.kind != Token::Identifier || previous.kind == Token::Dot ||
          next.kind == Token::Colon || previous.isKeyword("as"))
        return;
      size_t pos = token.spelling.begin() - text.begin();
      if (definitions.count(pos))
        return;
      occurrences[token.spelling].push_back(pos);
      auto found = byName.find(token.spelling);
      if (found == byName.end())
        return;
      Local *best = nullptr;
      for (size_t id : found->second) {
        Local &local = definitions.at(id);
        if (local.start <= pos && pos < local.end &&
            (!best || local.definition > best->definition))
          best = &local;
      }
      if (best) {
        best->uses.push_back(pos);
        targets[pos] = best->definition;
      }
    };
    walkTokens(text, visit);
  }

  const Local *at(size_t offset) const {
    auto it = targets.find(offset);
    return it == targets.end() ? nullptr : &definitions.at(it->second);
  }

  bool hasName(llvm::StringRef name) const {
    for (auto &[id, local] : definitions)
      if (local.name == name)
        return true;
    return false;
  }

  bool conflicts(const Local &local, llvm::StringRef name) const {
    if (name == local.name)
      return false;
    for (auto &[id, other] : definitions)
      if (other.name == name && other.start < local.end &&
          local.start < other.end)
        return true;
    // A formerly free use (e.g. a unique) must not become a local.
    auto uses = occurrences.find(name);
    if (uses != occurrences.end())
      for (size_t pos : uses->second)
        if (local.start <= pos && pos < local.end)
          return true;
    return false;
  }
};

} // namespace mlir::ent::completion
#endif
