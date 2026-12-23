static const Declaration *fieldOwner(const Document &, size_t);

void Workspace::Source::scan(StringRef path) {
  doc.starts = {0};
  for (size_t i = 0; i < doc.text.size(); ++i)
    if (doc.text[i] == '\n')
      doc.starts.push_back(i + 1);
  auto scan = scanEnt(doc.text);
  for (auto &import : scan.imports)
    imports.insert(import.name);
  for (auto &word : scan.declarations) {
    auto &kind = word.keyword;
    if (kind == "main" || kind == "world")
      continue;
    size_t pos = doc.starts[word.line] + word.column;
    entries.push_back({{path.str(), word.name, {}}, kind, pos});
    if (kind != "component" && kind != "unique" && kind != "enum" &&
        kind != "buffer")
      continue;
    StringRef record = StringRef(doc.text).drop_front(pos);
    Lexer header(record);
    header.next();
    if (header.next().kind != Token::LBrace)
      continue;
    for (auto member : completion::members(record, kind == "enum"))
      entries.push_back({{path.str(), word.name, member.name.str()},
                         kind,
                         size_t(member.name.begin() - doc.text.data())});
  }
}

void Indexer::quit() {
  {
    std::lock_guard<std::mutex> lock(mutex);
    stopping = true;
  }
  waiting.notify_all();
  done.notify_all();
}

bool Indexer::more(uint64_t &seen) {
  std::unique_lock<std::mutex> lock(mutex);
  done.wait(lock, [&] { return stopping || finished != seen; });
  seen = finished;
  return !stopping;
}

Indexer::~Indexer() {
  quit();
  for (auto &thread : threads)
    thread.join();
}

void Indexer::add(std::vector<Job> more,
                  llvm::function_ref<bool(const Job &)> keep,
                  llvm::function_ref<bool(const Job &)> first) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    llvm::erase_if(jobs, [&](const Job &job) { return !keep(job); });
    std::stable_partition(jobs.begin(), jobs.end(), first);
    jobs.insert(jobs.begin(), std::make_move_iterator(more.begin()),
                std::make_move_iterator(more.end()));
    // Half the machine at most: the reader's own programs run on it too.
    size_t most = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    while (threads.size() < std::min(most, jobs.size()))
      threads.emplace_back([this] { work(); });
  }
  waiting.notify_all();
}

void Indexer::work() {
  std::unique_lock<std::mutex> lock(mutex);
  while (true) {
    waiting.wait(lock, [&] { return stopping || !jobs.empty(); });
    if (stopping)
      return;
    Job job = std::move(jobs.front());
    jobs.pop_front();
    ++running;
    lock.unlock();
    if (job.checks) {
      auto check = job.check.lock();
      bool broken = false;
      if (check) {
        lock.lock();
        // (Only the first that is broken is told.)
        bool needed = check->broken.empty() || job.path < check->broken;
        lock.unlock();
        broken = needed && !analyze(job.path, job.text, directories, files,
                                    &job.files->overlay, /*preview=*/true)
                                .parsed;
      }
      lock.lock();
      if (broken && (check->broken.empty() || job.path < check->broken))
        check->broken = job.path;
      if (check)
        --check->left;
      --running;
      ++finished;
      done.notify_all();
      continue;
    }
    Result result{job.path, job.revision, {}, {}};
    result.analysis =
        analyze(job.path, job.text, directories, files, &job.files->overlay);
    result.locals.build(job.text, result.analysis.types);
    lock.lock();
    results.push_back(std::move(result));
    --running;
    ++finished;
    done.notify_all();
#ifdef __GLIBC__
    // Each thread's heap keeps what a file took; hundreds of files leave
    // hundreds of megabytes. Give them back when there is no more to do.
    if (jobs.empty() && !running) {
      lock.unlock();
      malloc_trim(0);
      lock.lock();
    }
#endif
  }
}

std::vector<Indexer::Result>
Indexer::take(std::optional<std::chrono::steady_clock::time_point> end) {
  std::unique_lock<std::mutex> lock(mutex);
  auto any = [&] { return !results.empty(); };
  if (end)
    done.wait_until(lock, *end, any);
  return std::exchange(results, {});
}

// Index declarations cheaply. Only compile a file when a semantic request
// reaches it. An edit invalidates the file and what imports it, at however
// many removes, and nothing else: most of a project does not import most
// of it.
void Workspace::refresh() {
  std::set<std::string> paths;
  auto roots = files.folders;
  if (roots.empty())
    for (auto &d : documents) {
      auto root = files.projectOf(d.getKey());
      if (!root.empty() && !llvm::is_contained(roots, root))
        roots.push_back(root);
    }
  for (auto &root : roots)
    if (root != "/")
      for (auto &path : files.sources(root))
        paths.insert(path);
  overlay.clear();
  for (auto &d : documents) {
    paths.insert(d.getKey().str());
    overlay[d.getKey().str()] = d.second.text;
  }
  // Names, not paths: a new or a removed file can change which module of a
  // name an import finds.
  std::set<std::string> changed;
  auto change = [&](const std::string &path) {
    changed.insert(llvm::sys::path::stem(path).str());
  };
  for (auto &path : paths) {
    std::unique_ptr<llvm::MemoryBuffer> buffer;
    StringRef text;
    std::optional<llvm::sys::TimePoint<>> stamp;
    auto it = overlay.find(path);
    if (it != overlay.end())
      text = it->second;
    else {
      llvm::sys::fs::file_status status;
      if (!llvm::sys::fs::status(path, status)) {
        stamp = status.getLastModificationTime();
        auto cached = sources.find(path);
        if (cached != sources.end() && cached->second.stamp == stamp &&
            cached->second.doc.text.size() == status.getSize())
          continue;
      }
      auto read = llvm::MemoryBuffer::getFile(path);
      if (!read) {
        if (sources.erase(path))
          change(path);
        continue;
      }
      buffer = std::move(*read);
      text = buffer->getBuffer();
    }
    auto [slot, added] = sources.try_emplace(path);
    auto &source = slot->second;
    if (!added && text == source.doc.text) {
      source.stamp = stamp;
      continue;
    }
    change(path);
    source = {};
    source.revision = ++revisions;
    source.stamp = stamp;
    source.doc.text = text.str();
    source.scan(path);
  }
  for (auto it = sources.begin(); it != sources.end();) {
    if (!paths.count(it->first)) {
      change(it->first);
      it = sources.erase(it);
    } else
      ++it;
  }
  for (auto it = outside.begin(); it != outside.end();) {
    llvm::sys::fs::file_status status;
    if (llvm::sys::fs::status(it->first, status) ||
        status.getLastModificationTime() != it->second) {
      change(it->first);
      it = outside.erase(it);
    } else
      ++it;
  }
  std::vector<std::string> next(changed.begin(), changed.end());
  if (next.empty())
    return;
  std::map<std::string, std::vector<std::string>> importers;
  for (auto &[path, source] : sources)
    for (auto &import : source.imports)
      importers[import].push_back(path);
  while (!next.empty()) {
    auto name = std::move(next.back());
    next.pop_back();
    for (auto &path : importers[name]) {
      auto &source = sources.at(path);
      source.analyzed = source.queued = false;
      source.revision = ++revisions;
      auto stem = llvm::sys::path::stem(path).str();
      if (changed.insert(stem).second)
        next.push_back(stem);
    }
  }
}

void Workspace::accept(Indexer::Result result) {
  auto found = sources.find(result.path);
  // (It was changed, or taken away, since it was asked for.)
  if (found == sources.end() || found->second.revision != result.revision)
    return;
  auto &source = found->second;
  auto &doc = source.doc;
  doc.latest = std::move(result.analysis);
  doc.locals = std::move(result.locals);
  doc.declarations = std::move(doc.latest.declarations);
  // Prefabs expand at their call sites and have no top-level IR op.
  for (auto &file : doc.latest.modules) {
    auto module = sources.find(file);
    if (module == sources.end()) {
      llvm::sys::fs::file_status status;
      if (!llvm::sys::fs::status(file, status))
        outside.try_emplace(file, status.getLastModificationTime());
      continue;
    }
    if (file == result.path)
      continue;
    for (auto &entry : module->second.entries) {
      if (entry.keyword != "prefab")
        continue;
      Declaration prefab;
      prefab.keyword = "prefab";
      prefab.kind = lsp::SymbolKind::Class;
      prefab.symbol =
          llvm::sys::path::stem(file).str() + "." + entry.target.owner;
      prefab.place.file = file;
      doc.declarations.push_back(std::move(prefab));
    }
  }
  source.analyzed = true;
  source.queued = false;
}

void Workspace::collect() {
  for (auto &result : indexer.take({}))
    accept(std::move(result));
}

void Workspace::add(std::vector<Indexer::Job> jobs,
                    const std::set<std::string> &paths) {
  indexer.add(
      std::move(jobs),
      [&](const Indexer::Job &job) {
        if (job.checks)
          return !job.check.expired();
        auto it = sources.find(job.path);
        return it != sources.end() && it->second.revision == job.revision;
      },
      [&](const Indexer::Job &job) {
        return job.checks || paths.count(job.path) != 0;
      });
}

bool Workspace::have(const std::set<std::string> &paths) {
  if (patient) {
    index(paths);
    return true;
  }
  index(paths, std::chrono::milliseconds(0));
  if (llvm::all_of(paths, [&](const std::string &path) {
        auto it = sources.find(path);
        return it == sources.end() || it->second.analyzed;
      }))
    return true;
  // (One that is not analyzed and not on its way was changed: asking again
  // has it done.)
  ready = [this, paths] {
    return llvm::all_of(paths, [&](const std::string &path) {
      auto it = sources.find(path);
      return it == sources.end() || !it->second.queued;
    });
  };
  return false;
}

bool Workspace::prepare(const lsp::URIForFile &file) {
  current = file;
  active = file.file().str();
  refresh();
  return have({active});
}

void Workspace::index(const std::set<std::string> &paths,
                      std::optional<std::chrono::milliseconds> budget) {
  collect();
  std::vector<Indexer::Job> jobs;
  std::shared_ptr<Indexer::Files> open;
  bool ready = true;
  for (auto &path : paths) {
    auto it = sources.find(path);
    if (it == sources.end() || it->second.analyzed)
      continue;
    ready = false;
    auto &source = it->second;
    if (source.queued)
      continue;
    if (!open) {
      open = std::make_shared<Indexer::Files>();
      for (auto &[file, text] : overlay)
        open->overlay[file] = open->texts[file] = text.str();
    }
    source.queued = true;
    lsp::Logger::debug("index {0}", path);
    jobs.push_back({path, source.doc.text, source.revision, open});
  }
  if (ready)
    return;
  add(std::move(jobs), paths);
  auto now = std::chrono::steady_clock::now();
  auto end = now + budget.value_or(std::chrono::hours(24));
  while (now < end && llvm::any_of(paths, [&](const std::string &path) {
           auto it = sources.find(path);
           return it != sources.end() && !it->second.analyzed;
         })) {
    for (auto &result : indexer.take(end))
      accept(std::move(result));
    now = std::chrono::steady_clock::now();
  }
}

std::optional<Target> Workspace::Source::identify(StringRef path, Token token,
                                                  Token prev,
                                                  Token next) const {
  if (token.kind != Token::Identifier || prev.isKeyword("import"))
    return {};
  size_t offset = token.spelling.begin() - doc.text.data();
  for (auto &entry : entries)
    if (entry.offset == offset)
      return entry.target;
  if (doc.locals.at(offset))
    return {};
  if (prev.kind == Token::Dot || next.kind == Token::Colon) {
    if (auto *owner = fieldOwner(doc, offset))
      return Target{owner->place.file, written(*owner).str(),
                    token.spelling.str()};
    return {};
  }
  auto [module, base] = token.spelling.split("::");
  if (base.empty()) {
    for (auto &entry : entries)
      if (entry.target.member.empty() && entry.target.owner == module)
        return entry.target;
    base = module;
    module = {};
  }
  std::optional<Target> result;
  for (auto &decl : doc.declarations) {
    auto prefix = StringRef(decl.symbol).split('.').first;
    if (written(decl) != base || !StringRef(decl.symbol).contains('.') ||
        !imports.count(prefix.str()) || (!module.empty() && module != prefix))
      continue;
    if (result && result->file != decl.place.file)
      return {};
    result = Target{decl.place.file, base.str(), {}};
  }
  return result;
}

std::optional<Target> Workspace::select(size_t pos) {
  auto &source = sources.at(active);
  std::optional<Target> result;
  completion::walkTokens(
      source.doc.text, [&](Token token, Token prev, Token next) {
        if (token.kind != Token::Identifier)
          return;
        auto name = token.spelling;
        if (name.contains("::"))
          name = name.rsplit("::").second;
        if (name.begin() == source.doc.text.data() + pos)
          result = source.identify(active, token, prev, next);
      });
  return result;
}

bool Workspace::editable(const Target &target) const {
  auto found = sources.find(target.file);
  if (found == sources.end())
    return false;
  if (!files.folders.empty() &&
      !llvm::any_of(files.folders, [&](StringRef root) {
        StringRef path = target.file;
        return path.consume_front(root) && path.starts_with("/");
      }))
    return false;
  return llvm::any_of(found->second.entries, [&](const Entry &e) {
    return e.target == target && !StringRef(e.keyword).starts_with("extern");
  });
}

lsp::URIForFile Workspace::uri(const std::string &path) const {
  if (path == active)
    return current;
  return llvm::cantFail(lsp::URIForFile::fromFile(path));
}

std::set<std::string> Workspace::dependents(const Target &target) const {
  std::set<std::string> paths{target.file, active};
  std::string module = llvm::sys::path::stem(target.file).str();
  for (auto &[path, src] : sources)
    if (src.imports.count(module))
      paths.insert(path);
  return paths;
}

Workspace::Uses Workspace::occurrences(const Target &target, bool include) {
  Uses uses;
  for (auto &path : dependents(target)) {
    if (!sources.count(path))
      continue;
    auto &source = sources.at(path);
    if (!source.analyzed)
      continue;
    completion::walkTokens(source.doc.text, [&](Token token, Token prev,
                                                Token next) {
      if (token.kind != Token::Identifier ||
          !token.spelling.ends_with(target.name()))
        return;
      auto id = source.identify(path, token, prev, next);
      if (!id || !(*id == target))
        return;
      size_t pos =
          token.spelling.end() - source.doc.text.data() - target.name().size();
      if (!include && llvm::any_of(source.entries, [&](const Entry &e) {
            return e.offset == pos;
          }))
        return;
      uses[path].push_back(pos);
    });
  }
  return uses;
}

std::set<std::string> Workspace::mentions(const Target &target) const {
  // A file without the name has no use of it.
  auto paths = dependents(target);
  for (auto it = paths.begin(); it != paths.end();) {
    auto source = sources.find(*it);
    if (source == sources.end() ||
        !StringRef(source->second.doc.text).contains(target.name()))
      it = paths.erase(it);
    else
      ++it;
  }
  return paths;
}

std::vector<lsp::Location> Workspace::references(const Target &target,
                                                 bool include) {
  std::vector<lsp::Location> result;
  for (auto &[path, positions] : occurrences(target, include))
    for (auto pos : positions)
      result.emplace_back(uri(path), sourceRange(sources.at(path).doc, pos,
                                                 target.name().size()));
  return result;
}

std::optional<std::string> Workspace::rename(const Target &target,
                                             StringRef name,
                                             lsp::WorkspaceEdit &edit) {
  if (!editable(target))
    return "Select a declaration inside the workspace.";
  auto paths = dependents(target);
  if (!have(paths))
    return std::nullopt;
  auto uses = occurrences(target, true);
  std::map<std::string, std::string> proposed;
  if (!uses.count(target.file))
    return "Cannot resolve the declaration.";
  for (auto &[path, positions] : uses) {
    auto &source = sources.at(path);
    auto &doc = source.doc;
    if (!doc.latest.parsed)
      return "Fix errors in " + path + " before renaming.";
    for (auto &entry : source.entries)
      if (entry.target.name() == name && !(entry.target == target) &&
          (target.member.empty() ? entry.target.member.empty()
                                 : entry.target.owner == target.owner &&
                                       !entry.target.member.empty()))
        return "Another declaration already uses this name.";
    if (target.member.empty() && name != target.name()) {
      for (auto &decl : doc.declarations)
        if (written(decl) == name)
          return "This name could shadow another declaration.";
      if (doc.locals.hasName(name))
        return "This name could capture a local binding.";
    }
    auto &changes = edit.changes[uri(path).uri().str()];
    auto &text = proposed[path];
    text = doc.text;
    for (auto pos : positions)
      changes.push_back(
          {sourceRange(doc, pos, target.name().size()), name.str()});
    for (auto pos : llvm::reverse(positions))
      text.replace(pos, target.name().size(), name.str());
  }
  // Check importers even if they had no matching use. A new export can
  // make an unrelated unqualified reference ambiguous in another file.
  std::vector<Indexer::Job> jobs;
  auto preview = std::make_shared<Indexer::Files>();
  std::string key =
      target.file + '\n' + target.owner + '\n' + target.member + '\n' + name.str();
  for (auto &path : paths) {
    auto found = sources.find(path);
    if (found == sources.end())
      continue;
    auto &source = found->second;
    key += '\n' + path + ' ' + std::to_string(source.revision);
    bool changes = proposed.count(path);
    if (!changes &&
        !llvm::is_contained(source.doc.latest.modules, target.file))
      continue;
    if (!source.doc.latest.parsed)
      return "Fix errors in " + path + " before renaming.";
    jobs.push_back({path, changes ? proposed.at(path) : source.doc.text,
                    source.revision, preview, /*checks=*/true, {}});
  }
  auto known = llvm::find_if(
      checks, [&](const auto &check) { return check->key == key; });
  std::shared_ptr<Indexer::Check> check;
  if (known != checks.end()) {
    check = *known;
  } else {
    for (auto &[path, text] : overlay)
      preview->texts[path] = text.str();
    for (auto &[path, text] : proposed)
      preview->texts[path] = text;
    for (auto &[path, text] : preview->texts)
      preview->overlay[path] = text;
    check = std::make_shared<Indexer::Check>();
    check->key = key;
    check->left = jobs.size();
    for (auto &job : jobs)
      job.check = check;
    checks.push_back(check);
    add(std::move(jobs));
  }
  uint64_t seen = 0;
  while (patient && check->left && indexer.more(seen))
    ;
  if (check->left) {
    ready = [check] { return check->left == 0; };
    edit = {};
    return std::nullopt;
  }
  llvm::erase(checks, check);
  if (!check->broken.empty())
    return "The rename would break " + check->broken + ".";
  return std::string();
}

void Server::onReferences(const ReferenceParams &params,
                          lsp::Callback<std::vector<lsp::Location>> reply) {
  std::vector<lsp::Location> result;
  auto &uri = params.textDocument.uri;
  auto it = documents.find(uri.file());
  if (it != documents.end()) {
    auto &doc = it->second;
    if (auto pos = nameOffset(doc, params.position)) {
      if (auto *local = doc.locals.at(*pos)) {
        for (auto use : local->uses)
          if (params.includeDeclaration || use != local->definition)
            result.emplace_back(uri, sourceRange(doc, use, local->name.size()));
      } else {
        if (!workspace.prepare(uri))
          return again<&Server::onReferences>(params, std::move(reply));
        if (auto target = workspace.select(*pos)) {
          if (!workspace.have(workspace.mentions(*target)))
            return again<&Server::onReferences>(params, std::move(reply));
          result = workspace.references(*target, params.includeDeclaration);
        }
      }
    }
  }
  reply(std::move(result));
}

llvm::json::Array Workspace::symbols(StringRef query) {
  refresh();
  llvm::json::Array results;
  for (auto &[path, src] : sources) {
    for (auto &entry : src.entries) {
      auto &target = entry.target;
      std::string name = target.owner;
      if (!target.member.empty())
        name += "." + target.member;
      if (!StringRef(name).contains_insensitive(query))
        continue;
      using K = lsp::SymbolKind;
      auto kind = llvm::StringSwitch<K>(entry.keyword)
                      .Cases({"system", "extern system", "fn", "proc",
                              "extern fn", "extern proc"},
                             K::Function)
                      .Case("enum", K::Enum)
                      .Case("schedule", K::Event)
                      .Case("unique", K::Variable)
                      .Case("relation", K::Interface)
                      .Case("buffer", K::Array)
                      .Default(K::Struct);
      if (!target.member.empty())
        kind = entry.keyword == "enum" ? K::EnumMember : K::Field;
      lsp::Location location(
          uri(path), sourceRange(src.doc, entry.offset, target.name().size()));
      results.push_back(llvm::json::Object{
          {"name", name},
          {"kind", int(kind)},
          {"containerName", llvm::sys::path::filename(path).str()},
          {"location",
           llvm::json::Object{{"uri", location.uri.uri().str()},
                              {"range", lsp::toJSON(location.range)}}}});
    }
  }
  return results;
}

void Server::onWorkspaceSymbols(const SymbolQuery &params,
                                lsp::Callback<llvm::json::Value> reply) {
  reply(workspace.symbols(params.query));
}

// Named uses provide navigation even for presence-only queries. Read and
// write labels come from compiler columns, never from a 'mut' annotation.
std::string Workspace::usage(const Target &target,
                             std::vector<lsp::Location> *jumps, size_t *left,
                             size_t *all) {
  if (!sources.count(target.file))
    return {};
  auto &entries = sources.at(target.file).entries;
  auto it = llvm::find_if(entries,
                          [&](const Entry &e) { return e.target == target; });
  if (it == entries.end())
    return {};
  bool system = it->keyword == "system" || it->keyword == "extern system";
  if (!system && it->keyword != "component" && it->keyword != "tag" &&
      it->keyword != "unique" && it->keyword != "buffer" &&
      it->keyword != "relation")
    return {};
  std::map<std::string, std::set<std::string>> groups;
  std::set<lsp::Location> places;
  auto add = [&](StringRef group, const std::string &path, const Entry &e) {
    auto &doc = sources.at(path).doc;
    std::string label = e.target.owner;
    if (path != target.file)
      label = llvm::sys::path::stem(path).str() + "::" + label;
    groups[group.str()].insert(label);
    places.emplace(uri(path),
                   sourceRange(doc, e.offset, e.target.name().size()));
  };
  // A hover does not keep the reader, nor what else they ask, waiting for a
  // module that hundreds import.
  auto paths = dependents(target);
  if (left && !patient)
    index(paths, std::chrono::milliseconds(200));
  else
    index(paths);
  auto uses = occurrences(target, false);
  for (auto &path : paths) {
    if (!sources.count(path))
      continue;
    auto &source = sources.at(path);
    if (all)
      ++*all;
    if (!source.analyzed) {
      if (left)
        ++*left;
      continue;
    }
    auto &doc = source.doc;
    for (auto pos : uses[path]) {
      const Entry *container = nullptr;
      for (auto &e : source.entries)
        if (e.offset < pos && e.target.member.empty())
          container = &e;
      if (!container)
        continue;
      // Do not attribute a later test or world block to a preceding system.
      StringRef body = StringRef(doc.text).slice(container->offset, pos);
      Lexer lexer(body);
      int depth = 0;
      bool closed = false;
      for (Token t = lexer.next(); t.kind != Token::Eof; t = lexer.next()) {
        if (t.kind == Token::LBrace)
          ++depth;
        if (t.kind == Token::RBrace && --depth == 0) {
          closed = true;
          break;
        }
      }
      if (closed || depth <= 0)
        continue;
      if (system && container->keyword == "schedule")
        add("Scheduled by", path, *container);
      if (!system && container->keyword == "prefab")
        add("Prefabs", path, *container);
    }
    for (auto &owner : doc.declarations) {
      if (owner.place.file != target.file || written(owner) != target.owner)
        continue;
      for (auto &decl : doc.declarations) {
        if (!sources.count(decl.place.file))
          continue;
        auto &list = sources.at(decl.place.file).entries;
        auto entry = llvm::find_if(list, [&](const Entry &e) {
          return e.target.member.empty() && e.target.owner == written(decl) &&
                 (e.keyword == "system" || e.keyword == "extern system");
        });
        if (entry == list.end())
          continue;
        if (system) {
          for (auto &wait : decl.waits) {
            StringRef dependency =
                StringRef(wait).split(" waits for @").second.split(':').first;
            if (dependency == owner.symbol)
              add("Waited on by", decl.place.file, *entry);
            if (decl.symbol == owner.symbol) {
              for (auto &other : doc.declarations)
                if (other.symbol == dependency &&
                    sources.count(other.place.file))
                  for (auto &e : sources.at(other.place.file).entries)
                    if (e.target.member.empty() &&
                        e.target.owner == written(other))
                      add("Waits for", other.place.file, e);
            }
          }
          continue;
        }
        auto record = [&](const auto &columns, StringRef group) {
          for (auto &[component, field] : columns)
            if (component == owner.symbol &&
                (target.member.empty() || target.member == field))
              add(field == "+"   ? "Added by"
                  : field == "-" ? "Removed by"
                                 : group,
                  decl.place.file, *entry);
        };
        if (target.member.empty())
          for (auto &[component, role] : decl.membership)
            if (component == owner.symbol)
              add(role, decl.place.file, *entry);
        record(decl.reads, "Read by");
        record(decl.writes, "Written by");
      }
    }
  }
  if (jumps)
    jumps->assign(places.begin(), places.end());
  std::string summary;
  for (auto &[group, names] : groups) {
    summary += "\n**" + group + "** ";
    for (auto &name : names)
      summary += "`" + name + "`, ";
    summary.resize(summary.size() - 2);
    summary += "\n";
  }
  return summary;
}

void Server::onImplementation(const lsp::TextDocumentPositionParams &params,
                              lsp::Callback<std::vector<lsp::Location>> reply) {
  std::vector<lsp::Location> result;
  auto &uri = params.textDocument.uri;
  auto it = documents.find(uri.file());
  if (it != documents.end())
    if (auto pos = nameOffset(it->second, params.position)) {
      if (!workspace.prepare(uri))
        return again<&Server::onImplementation>(params, std::move(reply));
      if (auto target = workspace.select(*pos)) {
        if (!workspace.have(workspace.dependents(*target)))
          return again<&Server::onImplementation>(params, std::move(reply));
        workspace.usage(*target, &result);
      }
    }
  reply(std::move(result));
}
