// A binding that starts with a string literal: the capacity of its type is
// what the compiler counted (22 bytes for "x{1}"), not one the program
// chose, unless it says `as text[N]`.
static bool isPlainText(StringRef afterName) {
  Lexer lexer(afterName.split('\n').first);
  if (lexer.next().spelling != "=" || lexer.next().kind != Token::String)
    return false;
  for (Token t = lexer.next(); t.kind != Token::Eof && t.kind != Token::Error &&
                               t.spelling != "let" && t.spelling != "var";
       t = lexer.next())
    if (t.spelling == "as")
      return false;
  return true;
}

// These handlers run against the settled revision, so byte offsets in
// compiler facts and local bindings refer to exactly the same buffer.
void Server::onHints(const HintParams &params,
                     lsp::Callback<llvm::json::Value> reply) {
  llvm::json::Array hints;
  auto it = documents.find(params.textDocument.uri.file());
  if (it == documents.end())
    return reply(std::move(hints));
  auto &doc = it->second;
  for (auto &[offset, value] : doc.latest.types.bindings) {
    auto *local = doc.locals.at(offset);
    if (!local || local->definition != offset || local->name == "_")
      continue;
    size_t end = offset + local->name.size();
    if (Lexer(StringRef(doc.text).drop_front(end)).next().kind == Token::Colon)
      continue;
    auto pos = sourceRange(doc, end, 0).start;
    if (pos < params.range.start)
      continue;
    if (!(pos < params.range.end))
      break;
    std::string type = value.type;
    if (type.empty() && !value.fields.empty())
      type = "row";
    if (type.empty())
      continue;
    if (StringRef(type).starts_with("text[") &&
        isPlainText(StringRef(doc.text).drop_front(end)))
      type = "text";
    hints.push_back(llvm::json::Object{
        {"position", lsp::toJSON(pos)}, {"kind", 1}, {"label", ": " + type}});
  }
  reply(std::move(hints));
}

static StringRef semanticKind(StringRef keyword) {
  return llvm::StringSwitch<StringRef>(keyword)
      .Cases({"component", "tag", "buffer", "set"}, "struct")
      .Cases({"system", "extern system"}, "method")
      .Cases({"fn", "proc", "extern fn", "extern proc", "prefab"}, "function")
      .Case("schedule", "event")
      .Case("enum", "enum")
      .Case("unique", "variable")
      .Case("archetype", "class")
      .Cases({"relation", "index"}, "type")
      .Default("");
}

void Server::onTokens(const lsp::DocumentSymbolParams &params,
                      lsp::Callback<llvm::json::Value> reply) {
  llvm::json::Array data;
  auto it = documents.find(params.textDocument.uri.file());
  if (it == documents.end())
    return reply(llvm::json::Value(nullptr));
  const auto &doc = it->second;
  StringRef text = doc.text;
  llvm::StringMap<StringRef> names;
  std::map<size_t, StringRef> definitions;
  for (auto &decl : doc.declarations) {
    auto kind = semanticKind(decl.keyword);
    if (kind.empty())
      continue;
    names[written(decl)] = kind;
    names[decl.symbol] = kind;
  }
  for (auto &word : scanEnt(text).declarations) {
    auto kind = semanticKind(word.keyword);
    if (kind.empty())
      continue;
    size_t offset = doc.starts[word.line] + word.column;
    definitions[offset] = kind;
    names[word.name] = kind;
    if (kind != "struct" && kind != "enum" && word.keyword != "unique")
      continue;
    auto record = text.drop_front(offset);
    Lexer header(record);
    header.next();
    if (header.next().kind != Token::LBrace)
      continue;
    for (auto member : completion::members(record, kind == "enum"))
      definitions[member.name.begin() - text.begin()] =
          kind == "enum" ? "enumMember" : "property";
  }
  // Delta positions count UTF-16 units. Scan each intervening span once,
  // including Unicode text before an interpolation on the same line.
  size_t line = 0, previous = 0;
  auto emit = [&](StringRef name, StringRef kind, int flags) {
    if (name.empty() || kind.empty())
      return;
    auto index = llvm::find(semanticKinds, kind) - std::begin(semanticKinds);
    if (index == std::size(semanticKinds))
      return;
    size_t offset = name.begin() - text.begin(), oldLine = line;
    while (line + 1 < doc.starts.size() && doc.starts[line + 1] <= offset)
      ++line;
    size_t start = line == oldLine ? previous : doc.starts[line];
    data.push_back(int(line - oldLine));
    data.push_back(utf16Length(text.slice(start, offset)));
    data.push_back(utf16Length(name));
    data.push_back(int(index));
    data.push_back(flags);
    previous = offset;
  };
  std::map<size_t, std::pair<StringRef, int>> locals;
  completion::walkTokens(text, [&](Token token, Token prev, Token next) {
    if (token.kind != Token::Identifier)
      return;
    auto name = token.spelling;
    size_t offset = name.begin() - text.begin();
    if (auto def = definitions.find(offset); def != definitions.end())
      return emit(name, def->second, 1);
    if (prev.isKeyword("import"))
      return emit(name, "namespace", 0);
    if (auto *local = doc.locals.at(offset)) {
      bool declaration = offset == local->definition;
      if (declaration)
        locals[offset] = {next.kind == Token::Colon && !prev.isKeyword("var")
                              ? "parameter"
                              : "variable",
                          prev.isKeyword("let") ? 2 : 0};
      auto [kind, flags] = locals[local->definition];
      return emit(name, kind, flags | int(declaration));
    }
    if (prev.kind == Token::Dot) {
      auto before = text.take_front(offset).rtrim().drop_back().rtrim();
      size_t start = before.size();
      while (start && isNameChar(before[start - 1]))
        --start;
      return emit(name,
                  names.lookup(before.drop_front(start)) == "enum"
                      ? "enumMember"
                      : "property",
                  0);
    }
    if (next.kind == Token::Colon)
      return emit(name, "property", 0);
    if (name.contains("::")) {
      auto [module, base] = name.split("::");
      emit(module, "namespace", 0);
      return emit(base, names.lookup((module + "." + base).str()), 0);
    }
    emit(name, names.lookup(name), 0);
  });
  reply(llvm::json::Object{{"data", std::move(data)}});
}

// Only remove an unused module if it consists entirely of standalone
// function definitions. A world, asset or transitive import can matter
// even when no exported identifier occurs in the importing document.
static bool unusedFunctions(StringRef text, const llvm::StringSet<> &used) {
  Lexer lexer(text);
  bool found = false;
  for (Token t = lexer.next(); t.kind != Token::Eof; t = lexer.next()) {
    if (!t.isKeyword("fn"))
      return false;
    Token name = lexer.next();
    if (name.kind != Token::Identifier || used.contains(name.spelling))
      return false;
    found = true;
    int depth = 0;
    do {
      t = lexer.next();
      if (t.kind == Token::Eof || t.kind == Token::Error ||
          t.kind == Token::Semicolon)
        return false;
      if (t.kind == Token::LBrace)
        ++depth;
      if (t.kind == Token::RBrace && --depth == 0)
        break;
    } while (true);
  }
  return found;
}

static std::vector<lsp::TextEdit>
organizeImports(const Document &doc,
                const llvm::StringMap<Document> &documents) {
  std::vector<lsp::TextEdit> edits;
  StringRef text = doc.text;
  llvm::StringSet<> used;
  completion::walkTokens(text, [&](Token t, Token prev, Token) {
    if (t.kind == Token::Identifier && !prev.isKeyword("import")) {
      used.insert(t.spelling.split("::").first);
      if (t.spelling.contains("::"))
        used.insert(t.spelling.split("::").second);
    }
  });
  llvm::StringMap<std::string> modules;
  for (auto &decl : doc.declarations)
    if (StringRef(decl.symbol).contains('.'))
      modules[StringRef(decl.symbol).split('.').first] = decl.place.file;
  std::map<std::string, std::string> group;
  int first = -1, last = -1;
  auto flush = [&] {
    if (first < 0)
      return;
    size_t start = doc.starts[first], end = last + 1 < int(doc.starts.size())
                                                ? doc.starts[last + 1]
                                                : text.size();
    StringRef old = text.slice(start, end);
    StringRef newline = old.contains("\r\n") ? "\r\n" : "\n";
    std::string replacement;
    for (auto &[name, line] : group) {
      if (!replacement.empty())
        replacement += newline.str();
      replacement += line;
    }
    if (!replacement.empty() && old.ends_with("\n"))
      replacement += newline.str();
    if (replacement != old)
      edits.push_back(
          {{sourceRange(doc, start, 0).start, sourceRange(doc, end, 0).start},
           replacement});
    first = -1;
    group.clear();
  };
  for (auto &word : scanEnt(text).imports) {
    auto line =
        text.drop_front(doc.starts[word.line]).split('\n').first.rtrim("\r");
    Lexer lexer(line);
    auto keyword = lexer.next(), name = lexer.next(), tail = lexer.next();
    if (tail.kind == Token::Semicolon)
      tail = lexer.next();
    // Comments, blank lines and inline statements separate groups.
    if (!keyword.isKeyword("import") || name.spelling != word.name ||
        tail.kind != Token::Eof || line.contains("//")) {
      flush();
      continue;
    }
    if (word.line != last + 1)
      flush();
    auto file = modules.lookup(word.name);
    std::unique_ptr<llvm::MemoryBuffer> buffer;
    StringRef source;
    auto open = documents.find(file);
    if (open != documents.end())
      source = open->second.text;
    else if (!file.empty()) {
      if (auto read = llvm::MemoryBuffer::getFile(file)) {
        buffer = std::move(*read);
        source = buffer->getBuffer();
      }
    }
    auto scan = scanEnt(source);
    if (source.empty() || !scan.imports.empty() ||
        llvm::any_of(scan.declarations,
                     [](const auto &d) { return d.keyword == "world"; })) {
      flush();
      continue;
    }
    if (first < 0)
      first = word.line;
    last = word.line;
    if (!doc.latest.parsed || used.contains(word.name) ||
        !unusedFunctions(source, used))
      group.emplace(word.name, line.str());
  }
  flush();
  return edits;
}
