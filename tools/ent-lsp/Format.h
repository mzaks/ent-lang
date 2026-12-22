#ifndef ENT_LSP_FORMAT_H
#define ENT_LSP_FORMAT_H

#include "Lexer.h"
#include "llvm/ADT/ArrayRef.h"
#include <string>
#include <vector>

namespace mlir::ent::format {

using llvm::StringRef;

inline bool operand(Token t) {
  return t.is(Token::Identifier) || t.is(Token::Integer) ||
         t.is(Token::Float) || t.is(Token::String) || t.is(Token::Char) ||
         t.is(Token::RParen) || t.is(Token::RBracket) || t.is(Token::RBrace);
}

inline bool keyword(StringRef word) {
  return word == "if" || word == "while" || word == "for" || word == "in" ||
         word == "until" || word == "where" || word == "let" || word == "var" ||
         word == "relation" || word == "optional" || word == "connect" ||
         word == "disconnect" || word == "with" || word == "without" ||
         word == "near" || word == "grid" || word == "run_if" ||
         word == "changed";
}

/// Distinguish the back of a reverse edge from subtraction after a subscript.
inline bool reverseEdge(llvm::ArrayRef<Token> tokens, size_t close) {
  unsigned depth = 1;
  while (close) {
    Token t = tokens[--close];
    if (t.is(Token::RBracket))
      ++depth;
    if (t.is(Token::LBracket) && !--depth)
      return close >= 2 && tokens[close - 2].is(Token::Less) &&
             (tokens[close - 1].is(Token::Minus) ||
              tokens[close - 1].is(Token::Tilde));
  }
  return false;
}

/// Decide the gap before token i. Arrows are multiple lexer tokens. Keep
/// relation paths tight and separate a function's result arrow from its type.
inline bool space(llvm::ArrayRef<Token> tokens, size_t i) {
  Token left = tokens[i - 1], right = tokens[i];
  Token before = i >= 2 ? tokens[i - 2] : Token{};
  Token after = i + 1 < tokens.size() ? tokens[i + 1] : Token{};
  if ((right.is(Token::Assign) &&
       (left.isKeyword("max") || left.isKeyword("min")) && operand(before) &&
       !before.isKeyword("let") && !before.isKeyword("var")) ||
      right.is(Token::Comma) || right.is(Token::Semicolon) ||
      right.is(Token::Colon) || right.is(Token::RParen) ||
      right.is(Token::RBracket) || left.is(Token::LParen) ||
      left.is(Token::LBracket) || left.is(Token::Dot) || right.is(Token::Dot) ||
      left.is(Token::DotDot) || right.is(Token::DotDot) ||
      (left.is(Token::LBrace) && right.is(Token::RBrace)))
    return false;
  auto link = [](Token t) { return t.is(Token::Minus) || t.is(Token::Tilde); };
  if ((link(left) && right.is(Token::Greater)) ||
      (left.is(Token::Less) && link(right) && after.is(Token::LBracket)) ||
      (left.is(Token::RParen) && link(right) && after.is(Token::LBracket)) ||
      (left.is(Token::RParen) && right.is(Token::Less) && link(after) &&
       i + 2 < tokens.size() && tokens[i + 2].is(Token::LBracket)) ||
      (link(left) && right.is(Token::LBracket) && before.is(Token::Less)) ||
      (left.is(Token::RBracket) && link(right) &&
       (after.is(Token::Greater) ||
        (after.is(Token::LParen) && reverseEdge(tokens, i - 1)))) ||
      (link(left) && right.is(Token::LParen) && before.is(Token::RBracket) &&
       reverseEdge(tokens, i - 2)) ||
      (left.is(Token::Greater) && link(before) && i >= 3 &&
       tokens[i - 3].is(Token::RBracket) && right.is(Token::LParen)) ||
      (right.is(Token::Star) && after.is(Token::RBracket)))
    return false;
  if (left.is(Token::Not) || left.is(Token::Tilde) ||
      (left.is(Token::Minus) &&
       ((i > 1 && !operand(before)) || before.isKeyword("in") ||
        before.isKeyword("if") || right.is(Token::LBracket))))
    return false;
  if (right.is(Token::LParen) || right.is(Token::LBracket)) {
    if (before.isKeyword("assert") && left.isKeyword("near") &&
        right.is(Token::LParen))
      return false;
    if (before.is(Token::Dot) || after.is(Token::RParen) ||
        before.isKeyword("system") || before.isKeyword("fn") ||
        before.isKeyword("proc") || before.isKeyword("schedule"))
      return !operand(left);
    return !operand(left) || keyword(left.spelling) || left.is(Token::RBrace);
  }
  return true;
}

/// Format whitespace only. Line breaks can distinguish a new statement
/// from a subscript. Preserve them and check the lexer still sees precisely
/// the same tokens, including the contents of interpolated strings.
inline bool source(StringRef input, std::string &output, unsigned width = 2,
                   char fill = ' ') {
  std::vector<Token::Kind> stack;
  std::vector<Token> tokens;
  StringRef newline = "\n";
  size_t lastContent = 0;
  while (!input.empty()) {
    auto [line, rest] = input.split('\n');
    if (line.size() < input.size())
      newline = line.ends_with("\r") ? "\r\n" : "\n";
    input = rest;
    line = line.rtrim(" \t\r");
    tokens.clear();
    Lexer lexer(line);
    unsigned indent = stack.size();
    bool leading = true;
    for (Token t = lexer.next(); !t.is(Token::Eof); t = lexer.next()) {
      if (t.is(Token::Error))
        return false;
      tokens.push_back(t);
      if (t.is(Token::RBrace) || t.is(Token::RParen) || t.is(Token::RBracket)) {
        if (stack.empty() || stack.back() != t.kind)
          return false;
        stack.pop_back();
        if (leading)
          indent = stack.size();
      } else {
        leading = false;
        if (t.is(Token::LBrace))
          stack.push_back(Token::RBrace);
        if (t.is(Token::LParen))
          stack.push_back(Token::RParen);
        if (t.is(Token::LBracket))
          stack.push_back(Token::RBracket);
        if (stack.size() > 256)
          return false;
      }
    }
    size_t start = output.size();
    if (!line.empty())
      output.append(indent * width, fill);
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (i && space(tokens, i))
        output += ' ';
      output += tokens[i].spelling;
    }
    StringRef tail =
        tokens.empty()
            ? line
            : line.drop_front(tokens.back().spelling.end() - line.begin());
    tail = tail.ltrim(" \t");
    if (!tail.empty()) {
      if (!tokens.empty())
        output += ' ';
      output += tail;
    }
    Lexer check(StringRef(output).drop_front(start));
    for (Token t : tokens)
      if (check.next().spelling != t.spelling)
        return false;
    if (!check.next().is(Token::Eof))
      return false;
    output += newline;
    if (!line.empty())
      lastContent = output.size();
  }
  output.resize(lastContent);
  return stack.empty();
}

} // namespace mlir::ent::format
#endif
