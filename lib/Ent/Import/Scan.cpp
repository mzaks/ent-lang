// What a source declares and imports, by its words alone: for an editor,
// while the file does not parse or a module of it cannot be found.

#include "Ent/Import.h"
#include "Lexer.h"

#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace mlir::ent;

SourceScan mlir::ent::scanEnt(StringRef text) {
  SourceScan scan;
  SmallVector<Token> tokens;
  Lexer lexer(text);
  do
    tokens.push_back(lexer.next());
  while (!tokens.back().is(Token::Eof));
  // (Never past the end: the last token is Eof, which is no name.)
  auto at = [&](size_t index) -> const Token & {
    return tokens[std::min(index, tokens.size() - 1)];
  };

  // Where a token stands; asked in the order they stand in.
  const char *seen = text.begin(), *lineStart = text.begin();
  int line = 0;
  auto add = [&](std::vector<SourceScan::Word> &words, StringRef keyword,
                 const Token &name) {
    const char *place = name.loc.getPointer();
    for (; seen < place; ++seen)
      if (*seen == '\n') {
        ++line;
        lineStart = seen + 1;
      }
    words.push_back({keyword.str(), name.spelling.str(), line,
                     int(place - lineStart)});
  };

  int depth = 0;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const Token &token = tokens[i];
    if (token.is(Token::LBrace) || token.is(Token::LParen) ||
        token.is(Token::LBracket)) {
      ++depth;
      continue;
    }
    if (token.is(Token::RBrace) || token.is(Token::RParen) ||
        token.is(Token::RBracket)) {
      depth = std::max(depth - 1, 0);
      continue;
    }
    if (!token.is(Token::Identifier))
      continue;
    // A declaration at the start of a line is one even where a bracket
    // before it is still open: the file is being written.
    const char *start = token.loc.getPointer();
    if (depth != 0 && start != text.begin() && start[-1] != '\n')
      continue;

    StringRef word = token.spelling;
    if ((word == "main" || word == "world") && at(i + 1).is(Token::LBrace)) {
      add(scan.declarations, word, token);
      depth = 0;
      continue;
    }
    // `index of Arena` is a type, and an index may end in `unique`: these
    // two declare something at the start of a line or after another
    // declaration's end.
    if (word == "unique" || word == "index") {
      StringRef before = text.take_front(start - text.begin()).rtrim(" \t");
      if (at(i + 1).isKeyword("of") ||
          !(before.empty() || before.ends_with("\n") ||
            before.ends_with("}") || before.ends_with(";")))
        continue;
    }
    std::string keyword = word.str();
    size_t name = i + 1;
    if (word == "transient" && at(name).isKeyword("unique"))
      keyword = at(name++).spelling.str();
    else if (word == "extern" &&
        (at(name).isKeyword("fn") || at(name).isKeyword("proc") ||
         at(name).isKeyword("system")))
      keyword += " " + at(name++).spelling.str();
    else if (word == "gpu" && at(name).isKeyword("system"))
      keyword = at(name++).spelling.str();
    else if (!llvm::StringSwitch<bool>(word)
                  .Cases({"component", "tag", "unique", "buffer", "set"}, true)
                  .Cases({"index", "relation", "archetype", "enum"}, true)
                  .Cases({"system", "fn", "proc", "schedule", "import", "prefab"}, true)
                  .Default(false))
      continue;
    // relation (Source)-[Name]->(Target)
    if (word == "relation" && at(name).is(Token::LParen)) {
      size_t end = name + 8;
      while (name < end && !at(name).is(Token::LBracket))
        ++name;
      ++name;
    }
    if (!at(name).is(Token::Identifier))
      continue;
    // (The bracket a relation's name is in closes after it.)
    bool bracketed = at(name - 1).is(Token::LBracket);
    add(word == "import" ? scan.imports : scan.declarations,
        word == "import" ? "" : StringRef(keyword), at(name));
    depth = bracketed ? 1 : 0;
    i = name;
  }
  return scan;
}
