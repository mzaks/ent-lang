#ifndef ENT_LSP_COMPLETION_H
#define ENT_LSP_COMPLETION_H

#include "Lexer.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <vector>

namespace mlir::ent::completion {

// The lexer returns an error token up to the cursor inside a string.
// Resume only inside the last unclosed, unescaped interpolation.
inline const char *interpolation(Token token) {
  if (token.kind != Token::Error || !token.spelling.starts_with("\""))
    return nullptr;
  const char *start = nullptr;
  auto rest = token.spelling.drop_front();
  while (!rest.empty()) {
    if (rest.consume_front("\\")) {
      if (!rest.empty()) rest = rest.drop_front();
      continue;
    }
    if (rest.front() == '{') start = rest.begin() + 1;
    if (rest.front() == '}') start = nullptr;
    rest = rest.drop_front();
  }
  return start;
}

struct Binding {
  llvm::StringRef name, type;
};

/// A view into the document up to the cursor. Keep incomplete scopes open
/// and discard names from closed blocks, even when importEnt could not
/// produce IR. All spellings refer to the document, not the token vector.
struct Context {
  using Text = llvm::StringRef;
  struct Frame {
    Text opener, head;
    size_t start;
    std::vector<Binding> names;
    std::vector<Text> assigned;
    unsigned commas = 0;
  };
  std::vector<Frame> scopes{{{}, {}, 0, {}, {}}};
  std::vector<Text> tokens;

  Text at(int i) const {
    return i < 0 || size_t(i) >= tokens.size() ? Text() : tokens[i];
  }
  Text last(int back = 0) const { return at(int(tokens.size()) - 1 - back); }

  // Read only the header of the block that is being entered.
  void enterBlock(Frame &block) {
    int end = tokens.size();
    for (int i = end - 1; i >= int(scopes.back().start); --i) {
      Text word = at(i);
      if (word == "}" || word == ";" || word == "else" || word == "loop")
        break;
      if ((word == "test" || word == "property") && at(i + 1).starts_with("\"")) {
        block.head = word;
        break;
      }
      bool query = word == "for";
      bool function = word == "system" || word == "fn" || word == "schedule" ||
                      word == "proc" || word == "prefab";
      if (!query && !function && word != "if")
        continue;
      block.head = word;
      if (word == "if" && at(i + 1) != "let")
        break;
      for (int j = i + 1; j < end; ++j) {
        if (at(j + 1) == ":") {
          int type = j + 2;
          if (at(type) == "mut")
            ++type;
          block.names.push_back({at(j), at(type)});
        } else if (query && at(j + 1) == "in" && at(j + 2) != "turn" &&
                   at(j - 1) != ":" && at(j - 1) != "mut") {
          // (Not what is gone over: `s: Shared in turn`, `Rows in turn`.)
          block.names.push_back({at(j), "index"});
        } else if (query && j == i + 1 &&
                   (at(j + 1) == "," || at(j + 1) == "with" ||
                    at(j + 1) == "without")) {
          block.names.push_back({at(j), "entity"});
        } else if (word == "if" && at(j - 1) == "let") {
          auto source = lookup(at(j + 2));
          block.names.push_back({at(j), source ? source->type : Text()});
        }
      }
      break;
    }
  }

  using Collect = llvm::function_ref<void(Binding, size_t, size_t)>;

  explicit Context(Text text, Collect collect = nullptr) {
    auto finish = [&](const Frame &frame, const char *end) {
      if (!collect || !frame.start)
        return;
      size_t start = tokens[frame.start - 1].end() - text.begin();
      for (auto binding : frame.names) {
        size_t visible = start;
        if ((frame.head == "for" || frame.head == "schedule") &&
            binding.type != "index" &&
            binding.name.begin() < text.begin() + start)
          visible = binding.name.end() - text.begin();
        collect(binding, visible, end - text.begin());
      }
    };
    Lexer lexer(text);
    for (Token t = lexer.next(); t.kind != Token::Eof; t = lexer.next()) {
      if (auto *start = interpolation(t)) {
        lexer = Lexer(Text(start, t.spelling.end() - start));
        continue;
      }
      Text word = t.spelling;
      Frame &frame = scopes.back();
      if (word == "{" || word == "(" || word == "[") {
        Frame child{word, last(), tokens.size() + 1, {}, {}};
        if (word == "{" && frame.head == "spawn")
          frame.assigned.push_back(last());
        else if (word == "{" && last() != "spawn" && last() != "row" &&
                 last() != "rows")
          enterBlock(child);
        scopes.push_back(std::move(child));
      } else if (word == "}" || word == ")" || word == "]") {
        if (scopes.size() > 1) {
          finish(frame, word.begin());
          if (word == "}")
            tokens.resize(frame.start - 1);
          bool inlineType =
              word == "}" && (frame.head == "row" || frame.head == "rows");
          scopes.pop_back();
          if (inlineType)
            continue;
        }
      } else if (word == ",") {
        if (frame.head == "spawn" && last() != "}")
          frame.assigned.push_back(last());
        ++frame.commas;
      } else if (word == ":") {
        frame.assigned.push_back(last());
        if (last(1) == "var")
          frame.names.push_back({last(), Lexer(lexer).next().spelling});
      } else if (word == "=" && last() == ")") {
        int i = int(tokens.size()) - 2;
        while (i >= 0 && at(i) != "(" && at(i) != "{" && at(i) != "}")
          --i;
        if (at(i) == "(" && (at(i - 1) == "let" || at(i - 1) == "var"))
          for (++i; i < int(tokens.size()) - 1; i += 2)
            frame.names.push_back({at(i), {}});
      } else if (word == "=" && (last(1) == "var" || last(1) == "let") &&
                 last(2) != "if" && last(2) != ",") {
        frame.names.push_back({last(), {}});
      }
      tokens.push_back(word);
    }
    for (const auto &frame : scopes)
      finish(frame, text.end());
  }

  const Binding *lookup(Text name) const {
    for (auto &frame : llvm::reverse(scopes))
      for (auto &binding : llvm::reverse(frame.names))
        if (binding.name == name)
          return &binding;
    return nullptr;
  }

  bool queryType() const {
    if (last() != ":" && last() != "mut" && last() != "with" &&
        last() != "without")
      return false;
    for (auto word : llvm::reverse(tokens)) {
      if (word == "for")
        return true;
      if (word == "{" || word == "}" || word == ";" || word == "=")
        break;
    }
    return false;
  }
};

/// Split declaration fields or parameters at top-level commas, keeping
/// compound types (text[62], row of sensors) intact.
inline std::vector<Binding> members(llvm::StringRef code, bool cases = false) {
  std::vector<Binding> result;
  Lexer lexer(code);
  unsigned depth = 0;
  llvm::StringRef name;
  const char *type = nullptr, *typeEnd = nullptr;
  for (Token t = lexer.next(); t.kind != Token::Eof; t = lexer.next()) {
    auto word = t.spelling;
    bool close = word == "}" || word == ")" || word == "]";
    if (depth == 1 && (word == "," || close)) {
      if (!name.empty() && (type || cases))
        result.push_back(
            {name, type ? llvm::StringRef(type, (typeEnd ? typeEnd
                                                         : word.begin()) -
                                                    type)
                              .trim()
                        : llvm::StringRef()});
      name = {};
      type = typeEnd = nullptr;
    } else if (depth == 1 && word == ":") {
      type = word.end();
    } else if (depth == 1 && type && word == "=") {
      // (A unique's field with what it starts as.)
      typeEnd = word.begin();
    } else if (depth == 1 && name.empty() && t.kind == Token::Identifier) {
      name = word;
    }
    if (word == "{" || word == "(" || word == "[")
      ++depth;
    if (close && depth && !--depth)
      break;
  }
  return result;
}

} // namespace mlir::ent::completion
#endif
