// The language server of ent-lang: what an editor shows of a `.ent` file
// while it is read. It runs the compiler's own front end on every change
// and answers from what that found:
//
// - the errors and warnings of the importer, the verifier, scheduling and
//   lowering, where they are;
// - the outline of a file: its components, uniques, enums, systems, fns,
//   schedules;
// - where a name is declared, also in an imported module;
// - local binding types, references for rename, and expression types;
// - completion, signature help and source formatting;
// - on hovering over a name: its declaration with the comment above it,
//   and for a system what it reads and writes and what it waits for in a
//   schedule.
//
// Modules are found as `tools/ent` finds them: next to the importing file,
// in the `-I` directories, and in the devices and library modules that
// come with the compiler. One that is in none of these (its directory is
// given with `-I` when the program is built, which an editor does not know)
// is looked for in the whole project, and a note says where it was found.
// An imported file is read as it is on disk.
//
// While a file does not parse, its words alone say what it and its modules
// declare: enough for the outline, for going to a definition and for
// showing one.

#include "Format.h"
#include "Locals.h"
#include "Ent/Access.h"
#include "Ent/EntDialect.h"
#include "Ent/EntOps.h"
#include "Ent/Import.h"
#include "Ent/Passes.h"
#include "Ent/Structure.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/LSP/Logging.h"
#include "llvm/Support/LSP/Protocol.h"
#include "llvm/Support/LSP/Transport.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"

#include "llvm/Support/SHA256.h"

#include <chrono>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <set>

using namespace mlir;
using namespace mlir::ent;
namespace lsp = llvm::lsp;

namespace {

//===----------------------------------------------------------------------===//
// What the compiler found
//===----------------------------------------------------------------------===//

/// A place in a file; `line` and `column` count from 0, as editors do.
struct Place {
  std::string file;
  int line = 0, column = 0;
};

/// Something a program declares at its top level.
struct Declaration {
  /// As the IR names it: `Position`, or `clock.Time` for a module's.
  std::string symbol;
  /// The keyword it is declared with.
  StringRef keyword;
  lsp::SymbolKind kind;
  Place place;
  /// For a system: what it reads and writes, and what it waits for.
  std::string access;
  std::vector<std::string> waits;
  std::set<std::pair<std::string, std::string>> reads, writes, membership;
};

struct Fix {
  size_t offset, length;
  std::string replacement, title;
};

/// An error, warning or remark of the compiler.
struct Finding {
  DiagnosticSeverity severity;
  Place place;
  std::string message;
  std::vector<std::pair<Place, std::string>> notes;
  size_t length = 1;
  std::string help = {};
  std::optional<Fix> fix = {};
};

/// What one run of the front end over a file gave.
struct Analysis {
  SourceTypes types;
  std::vector<std::string> modules;
  bool parsed = false;
  std::vector<Declaration> declarations;
  std::vector<Finding> findings;
  std::vector<Declaration> tests;
};

Place placeOf(Location location) {
  Place place;
  if (auto at = location->findInstanceOf<FileLineColLoc>()) {
    place.file = at.getFilename().str();
    place.line = std::max<int>(at.getLine(), 1) - 1;
    place.column = std::max<int>(at.getColumn(), 1) - 1;
  }
  return place;
}

/// The keyword and the kind of a top-level op, or no keyword for one that
/// is not a declaration of the program's.
std::pair<StringRef, lsp::SymbolKind> describe(Operation *op) {
  if (auto component = dyn_cast<ComponentOp>(op))
    return {component.getFieldNames().empty() ? "tag" : "component",
            lsp::SymbolKind::Struct};
  if (isa<ResourceOp>(op))
    return {"unique", lsp::SymbolKind::Variable};
  if (isa<BufferOp>(op))
    return {op->hasAttr("ent.index") ? "index" : "buffer",
            lsp::SymbolKind::Array};
  if (isa<RelationOp>(op))
    return {"relation", lsp::SymbolKind::Interface};
  if (isa<ArchetypeOp>(op))
    return {"archetype", lsp::SymbolKind::Class};
  if (isa<EnumOp>(op))
    return {"enum", lsp::SymbolKind::Enum};
  if (isa<SystemOp>(op))
    return {"system", lsp::SymbolKind::Function};
  if (isa<ExternOp>(op))
    return {"extern system", lsp::SymbolKind::Function};
  if (auto function = dyn_cast<FunctionOp>(op))
    return {function.isDefined() ? "fn"
                                 : function.getProc() ? "extern proc"
                                                      : "extern fn",
            lsp::SymbolKind::Method};
  if (isa<ScheduleOp>(op))
    return {"schedule", lsp::SymbolKind::Event};
  if (isa<MainOp>(op))
    return {"main", lsp::SymbolKind::Namespace};
  return {StringRef(), lsp::SymbolKind::Null};
}

/// What a system reads or writes, for a reader: the fields by the
/// component or unique they belong to, whichever archetypes hold them
/// (`Ghost.{col, row}`, `Score`), and, of what it writes, the archetypes
/// whose entities it makes or takes away.
std::string summarize(const llvm::SetVector<Column> &columns, bool writes) {
  std::vector<std::pair<std::string, std::vector<std::string>>> groups;
  std::vector<std::string> archetypes;
  auto add = [](std::vector<std::string> &list, StringRef item) {
    if (!llvm::is_contained(list, item))
      list.push_back(item.str());
  };
  for (const Column &column : columns) {
    auto [archetype, component, field] = column;
    if (component.getValue().empty()) {
      // An archetype's count and ids: who is there.
      if (archetype && writes)
        add(archetypes, archetype.getValue());
      continue;
    }
    StringRef name = component.getValue();
    auto group = llvm::find_if(groups,
                               [&](auto &entry) { return entry.first == name; });
    if (group == groups.end()) {
      groups.push_back({name.str(), {}});
      group = std::prev(groups.end());
    }
    StringRef part = field.getValue();
    add(group->second, part.empty() ? (archetype ? "is there" : "edges")
                           : part == "+"   ? "added"
                             : part == "-" ? "removed"
                                           : part);
  }
  std::string text;
  for (auto &[name, fields] : groups) {
    text += text.empty() ? "" : ", ";
    // A unique written `unique Score: i32` is its one value.
    if (fields.size() == 1 && fields.front() == "value")
      text += "`" + name + "`";
    else if (fields.size() == 1)
      text += "`" + name + "." + fields.front() + "`";
    else
      text += "`" + name + ".{" + llvm::join(fields, ", ") + "}`";
  }
  if (!archetypes.empty())
    text += std::string(text.empty() ? "" : "; ") + "the entities of `" +
            llvm::join(archetypes, "`, `") + "`";
  return text.empty() ? std::string("nothing") : text;
}

//===----------------------------------------------------------------------===//
// Modules somewhere in the project
//===----------------------------------------------------------------------===//

/// The `.ent` files of the projects that are open: the directories that
/// have a module of a name.
class ProjectFiles {
public:
  bool searchProject = true;
  /// The folders open in the editor.
  std::vector<std::string> folders;

  /// The project a file belongs to: the repository it is in, inside the
  /// open folder if there is one; else that folder. Empty if neither.
  std::string projectOf(StringRef file) const {
    std::string open;
    for (const std::string &folder : folders)
      if (isInside(file, folder) && folder.size() > open.size())
        open = folder;
    for (StringRef dir = llvm::sys::path::parent_path(file); !dir.empty();
         dir = llvm::sys::path::parent_path(dir)) {
      SmallString<256> git(dir);
      llvm::sys::path::append(git, ".git");
      if (llvm::sys::fs::exists(git))
        return dir.str();
      if (dir == open)
        break;
    }
    return open;
  }

  std::vector<std::string> sources(StringRef project) {
    Listing listing;
    list(project, listing);
    std::vector<std::string> result;
    for (auto &entry : listing.directories)
      for (auto &dir : entry.second)
        result.push_back(dir + "/" + entry.getKey().str() + ".ent");
    return result;
  }

  /// The directories of `project` with a file `name`.ent. (A copy: the
  /// workspace's threads ask as well, and the listing is read again.)
  std::vector<std::string> directoriesOf(StringRef project, StringRef name) {
    std::lock_guard<std::mutex> lock(listingsMutex);
    Listing &listing = listings[project];
    auto now = std::chrono::steady_clock::now();
    if (!listing.read || now - listing.at > std::chrono::seconds(5)) {
      list(project, listing);
      listing.read = true;
      listing.at = std::chrono::steady_clock::now();
    }
    auto found = listing.directories.find(name);
    if (found == listing.directories.end())
      return {};
    return found->second;
  }

private:
  struct Listing {
    llvm::StringMap<std::vector<std::string>> directories;
    std::chrono::steady_clock::time_point at;
    bool read = false;
  };

  static bool isInside(StringRef file, StringRef folder) {
    return file.consume_front(folder) &&
           (folder.ends_with("/") || file.starts_with("/"));
  }

  static void list(StringRef project, Listing &listing) {
    listing.directories.clear();
    // Not what is hidden, built or fetched; and not without end.
    unsigned left = 200000;
    // (Nor a repository in this one: a project of its own, as `projectOf`
    // has it, and it may be a copy of this one that a tool checked out.)
    auto isRepository = [](StringRef folder) {
      SmallString<256> git(folder);
      llvm::sys::path::append(git, ".git");
      return llvm::sys::fs::exists(git);
    };
    bool repository = isRepository(project);
    std::error_code problem;
    for (llvm::sys::fs::recursive_directory_iterator
             entry(project, problem, /*follow_symlinks=*/false),
         end;
         entry != end && left; entry.increment(problem), --left) {
      // (A directory that cannot be read is passed by.)
      problem.clear();
      StringRef path = entry->path();
      StringRef name = llvm::sys::path::filename(path);
      if (entry->type() == llvm::sys::fs::file_type::directory_file) {
        if (name.starts_with(".") || name == "build" || name == "dist" ||
            name == "node_modules" || name == "target" ||
            (repository && isRepository(path)))
          entry.no_push();
      } else if (entry->type() == llvm::sys::fs::file_type::regular_file && name.consume_back(".ent")) {
        listing.directories[name].push_back(
            llvm::sys::path::parent_path(path).str());
      }
    }
    for (auto &entry : listing.directories)
      llvm::sort(entry.second);
  }

  std::mutex listingsMutex;
  llvm::StringMap<Listing> listings;
};

bool hasModule(StringRef directory, StringRef name) {
  SmallString<256> path(directory);
  llvm::sys::path::append(path, name + ".ent");
  return llvm::sys::fs::is_regular_file(path);
}

/// How many steps it is from one directory to another.
int stepsBetween(StringRef a, StringRef b) {
  auto i = llvm::sys::path::begin(a), aEnd = llvm::sys::path::end(a);
  auto j = llvm::sys::path::begin(b), bEnd = llvm::sys::path::end(b);
  while (i != aEnd && j != bEnd && *i == *j) {
    ++i;
    ++j;
  }
  return std::distance(i, aEnd) + std::distance(j, bEnd);
}

/// Finds the modules of one program that are in no directory they are
/// looked for in, as `-I` would have: a directory, once taken, is there
/// for every import after it.
class ModuleSearch {
public:
  ModuleSearch(ProjectFiles &files, StringRef program)
      : files(files), project(files.searchProject ? files.projectOf(program) : "") {}

  /// A directory that was taken, and the import it was taken for.
  struct Guess {
    Place place;
    std::string message;
  };
  std::vector<Guess> guesses;

  /// The file of a module that is not next to `importer`: in a directory
  /// that was taken, for this import or for another of the file's, else
  /// nowhere (it may still be in one of `searched`).
  std::string find(StringRef name, StringRef importer, StringRef text,
                   ArrayRef<std::string> searched) {
    // First all this file does not find: a module of the compiler's may
    // have its name in a directory taken for another, which `-I` puts first.
    if (!project.empty() && asked.insert(importer).second)
      takeFor(importer, text, searched);
    for (const std::string &directory : taken)
      if (hasModule(directory, name)) {
        SmallString<256> path(directory);
        llvm::sys::path::append(path, name + ".ent");
        return std::string(path);
      }
    return {};
  }

private:
  /// Take the directories that have what `importer` imports and does not
  /// find: the one that has the most of it, then the nearest.
  void takeFor(StringRef importer, StringRef text,
               ArrayRef<std::string> searched) {
    std::vector<SourceScan::Word> missing;
    llvm::StringMap<int> has;
    for (SourceScan::Word &import : scanEnt(text).imports) {
      auto there = [&](const std::string &directory) {
        return hasModule(directory, import.name);
      };
      if (llvm::any_of(searched, there) || llvm::any_of(taken, there) ||
          llvm::any_of(missing, [&](const SourceScan::Word &other) {
            return other.name == import.name;
          }))
        continue;
      for (const std::string &directory :
           files.directoriesOf(project, import.name))
        ++has[directory];
      missing.push_back(std::move(import));
    }
    StringRef from = llvm::sys::path::parent_path(importer);
    for (const SourceScan::Word &import : missing) {
      if (llvm::any_of(taken, [&](const std::string &directory) {
            return hasModule(directory, import.name);
          }))
        continue;
      std::vector<std::string> best;
      std::pair<int, int> bestRank;
      for (const std::string &directory :
           files.directoriesOf(project, import.name)) {
        // (The listing may be older than the files.)
        if (!hasModule(directory, import.name))
          continue;
        std::pair<int, int> rank(has.lookup(directory),
                                 -stepsBetween(from, directory));
        if (best.empty() || rank > bestRank) {
          best.clear();
          bestRank = rank;
        }
        if (rank == bestRank)
          best.push_back(directory);
      }
      if (best.empty())
        continue;
      taken.push_back(best.front());
      std::string message = "module '" + import.name + "' found in '" +
                            shown(best.front()) + "'; build with '-I " +
                            shown(best.front()) + "'";
      if (best.size() > 1) {
        message += " (as likely: ";
        for (size_t i = 1; i < best.size(); ++i)
          message += (i > 1 ? ", '" : "'") + shown(best[i]) + "'";
        message += ")";
      }
      guesses.push_back(
          {{importer.str(), import.line, import.column}, std::move(message)});
    }
  }

  /// A directory as it is called from the project's own.
  std::string shown(StringRef directory) const {
    if (directory == project)
      return ".";
    directory.consume_front(project);
    return directory.ltrim('/').str();
  }

  ProjectFiles &files;
  std::string project;
  std::vector<std::string> taken;
  /// The files whose imports were looked for.
  llvm::StringSet<> asked;
};

/// What the words of a file that does not parse declare, and those of the
/// modules it imports that can be found.
void scanProgram(StringRef path, StringRef text, StringRef module,
                 ArrayRef<std::string> directories, ModuleSearch &search,
                 llvm::StringSet<> &visited,
                 std::vector<Declaration> &declarations) {
  SourceScan scan = scanEnt(text);
  // (A fn said before it is given a body is where its body is.)
  llvm::StringMap<size_t> functions;
  for (const SourceScan::Word &word : scan.declarations) {
    Declaration declaration;
    StringRef name = word.name;
    // As the importer names the system it makes of a `world`.
    bool world = word.keyword == "world";
    declaration.symbol = (module.empty() ? "" : module.str() + ".") +
                         (world ? "world_setup" : name.str());
    // (One of those `describe` has, which stay.)
    using Kind = std::pair<StringRef, lsp::SymbolKind>;
    std::tie(declaration.keyword, declaration.kind) =
        llvm::StringSwitch<Kind>(word.keyword)
            .Case("component", {"component", lsp::SymbolKind::Struct})
            .Case("tag", {"tag", lsp::SymbolKind::Struct})
            .Case("unique", {"unique", lsp::SymbolKind::Variable})
            .Case("buffer", {"buffer", lsp::SymbolKind::Array})
            .Case("set", {"buffer", lsp::SymbolKind::Array})
            .Case("index", {"index", lsp::SymbolKind::Array})
            .Case("relation", {"relation", lsp::SymbolKind::Interface})
            .Case("archetype", {"archetype", lsp::SymbolKind::Class})
            .Case("enum", {"enum", lsp::SymbolKind::Enum})
            .Case("system", {"system", lsp::SymbolKind::Function})
            .Case("world", {"system", lsp::SymbolKind::Function})
            .Case("extern system",
                  {"extern system", lsp::SymbolKind::Function})
            .Case("fn", {"fn", lsp::SymbolKind::Method})
            .Case("prefab", {"prefab", lsp::SymbolKind::Class})
            .Case("proc", {"fn", lsp::SymbolKind::Method})
            .Case("extern fn", {"extern fn", lsp::SymbolKind::Method})
            .Case("extern proc", {"extern proc", lsp::SymbolKind::Method})
            .Case("schedule", {"schedule", lsp::SymbolKind::Event})
            .Default({"main", lsp::SymbolKind::Namespace});
    declaration.place = {path.str(), word.line, word.column};
    if (word.keyword == "fn" || word.keyword == "proc") {
      auto [known, added] =
          functions.try_emplace(word.name, declarations.size());
      if (!added) {
        declarations[known->second] = std::move(declaration);
        continue;
      }
    }
    declarations.push_back(std::move(declaration));
  }
  SmallVector<std::string> first = moduleDirectories(path);
  SmallVector<std::string> searched(first);
  llvm::append_range(searched, directories);
  for (const SourceScan::Word &import : scan.imports) {
    auto fileIn = [&](ArrayRef<std::string> places) -> std::string {
      for (const std::string &directory : places)
        if (hasModule(directory, import.name)) {
          SmallString<256> file(directory);
          llvm::sys::path::append(file, import.name + ".ent");
          return std::string(file);
        }
      return {};
    };
    std::string file = fileIn(first);
    if (file.empty())
      file = search.find(import.name, path, text, searched);
    if (file.empty())
      file = fileIn(directories);
    SmallString<256> real;
    if (file.empty() || llvm::sys::fs::real_path(file, real) ||
        !visited.insert(real).second)
      continue;
    if (auto buffer = llvm::MemoryBuffer::getFile(real))
      scanProgram(real, (*buffer)->getBuffer(), import.name, directories,
                  search, visited, declarations);
  }
}

/// A failed field can be omitted without discarding the other fields or
/// changing the component's capacity. Remember which follow-on errors this
/// could cause when a statement uses the omitted field.
static bool maskField(std::string &copy, size_t start, size_t error,
                      llvm::StringSet<> &dependent) {
  StringRef text = copy;
  Lexer lexer(text.drop_front(start));
  Token kind = lexer.next(), name = lexer.next(), open = lexer.next();
  if (!name.is(Token::Identifier))
    return false;
  size_t end;
  if (kind.isKeyword("unique") && open.is(Token::Colon)) {
    Token type = lexer.next();
    if (!type.is(Token::Identifier) ||
        type.spelling.begin() != text.begin() + error)
      return false;
    end = type.spelling.end() - text.begin();
    dependent.insert(("unknown name '" + name.spelling + "'").str());
  } else {
    if (!open.is(Token::LBrace))
      return false;
    Token field = lexer.next();
    for (;;) {
      if (!field.is(Token::Identifier))
        return false;
      Token t = lexer.next();
      while (!t.is(Token::Comma) && !t.is(Token::RBrace)) {
        if (t.is(Token::Error) || t.is(Token::Eof) || t.is(Token::LBrace))
          return false;
        t = lexer.next();
      }
      end = (t.is(Token::Comma) ? t.spelling.end() : t.spelling.begin()) -
            text.begin();
      if (end > error || (t.is(Token::RBrace) && end == error))
        break;
      if (t.is(Token::RBrace))
        return false;
      field = lexer.next();
    }
    start = field.spelling.begin() - text.begin();
    if (error < start)
      return false;
    dependent.insert((kind.spelling + " '" + name.spelling +
                      "' has no field '" + field.spelling + "'")
                         .str());
  }
  for (size_t i = start; i < end; ++i)
    if (copy[i] != '\n' && copy[i] != '\r')
      copy[i] = ' ';
  return true;
}

/// Find a complete statement without consuming the surrounding block. Use
/// tokens so braces inside comments and string literals cannot end a block.
/// For errors in a result expression keep the function signature as a
/// forward declaration. Never guess past an unmatched delimiter.
static bool maskFailure(std::string &copy, const SourceTypes &types,
                        size_t error, llvm::StringSet<> &dependent) {
  bool statement = types.failedStatement != StringRef::npos;
  size_t start = statement ? types.failedStatement : types.failedDeclaration;
  if (start >= copy.size() || error < start || error >= copy.size())
    return false;
  StringRef text = copy;
  Lexer lexer(text.drop_front(start));
  Token first = lexer.next();
  if (!statement && (first.isKeyword("component") || first.isKeyword("unique")))
    return maskField(copy, start, error, dependent);
  if (!statement && first.isKeyword("import")) {
    size_t end = lexer.next().spelling.end() - text.begin();
    std::fill(copy.begin() + start, copy.begin() + end, ' ');
    return true;
  }
  bool function = first.isKeyword("fn") || first.isKeyword("proc");
  if (!statement && !function && !first.isKeyword("system") &&
      !first.isKeyword("world") && !first.isKeyword("schedule") &&
      !first.isKeyword("main") && !first.isKeyword("test"))
    return false;

  SmallVector<Token::Kind> stack;
  size_t end = start;
  bool body = false;
  Token previous;
  for (Token t = first;; t = lexer.next()) {
    if (t.is(Token::Error) || t.is(Token::Eof))
      return false;
    size_t pos = t.spelling.begin() - text.begin();
    if (stack.empty()) {
      if (t.is(Token::RBrace))
        break;
      if (t.is(Token::Semicolon)) {
        end = pos + 1;
        break;
      }
      // A statement can share a line with its successor. Split only
      // after a complete operand, never in the middle of a continued RHS.
      if (statement && end > error && t.is(Token::Identifier) &&
          (previous.is(Token::Identifier) || previous.is(Token::Integer) ||
           previous.is(Token::Float) || previous.is(Token::String) ||
           previous.is(Token::Char) || previous.is(Token::RParen) ||
           previous.is(Token::RBracket)) &&
          !previous.isKeyword("as") && !t.isKeyword("as") &&
          !t.isKeyword("min") && !t.isKeyword("max") &&
          (text.slice(end, pos).contains('\n') || t.isKeyword("let") ||
           t.isKeyword("var") || t.isKeyword("spawn") ||
           Lexer(lexer).next().is(Token::Dot) ||
           Lexer(lexer).next().is(Token::Assign)))
        break;
      if (t.is(Token::LBrace) && !statement) {
        body = true;
        start = pos + (function ? 0 : 1);
      }
    }
    switch (t.kind) {
    case Token::LBrace:
      stack.push_back(Token::RBrace);
      break;
    case Token::LParen:
      stack.push_back(Token::RParen);
      break;
    case Token::LBracket:
      stack.push_back(Token::RBracket);
      break;
    case Token::RBrace:
    case Token::RParen:
    case Token::RBracket:
      if (stack.empty() || stack.pop_back_val() != t.kind)
        return false;
      break;
    default:
      break;
    }
    previous = t;
    end = t.spelling.end() - text.begin();
    if (stack.empty() && t.is(Token::RBrace)) {
      if (body && !function)
        end = pos;
      break;
    }
  }
  if ((!statement && !body) || error < start || error >= end)
    return false;
  for (size_t i = start; i < end; ++i)
    if (copy[i] != '\n' && copy[i] != '\r')
      copy[i] = ' ';
  return true;
}

/// Suggest only a unique nearest spelling. A transposition costs two edits.
static std::string closest(StringRef word, ArrayRef<StringRef> choices) {
  unsigned best = word.size() >= 5 ? 2 : 1;
  StringRef result;
  bool tied = false;
  for (StringRef choice : choices) {
    unsigned distance = word.edit_distance(choice, true, best);
    if (!distance)
      return {};
    if (distance > best)
      continue;
    if (!result.empty() && distance == best) {
      tied |= choice != result;
      continue;
    }
    result = choice;
    best = distance;
    tied = false;
  }
  return tied ? std::string() : result.str();
}

/// The modules a file can import, by name. (One in two directories is one
/// choice.)
static std::vector<std::string>
modulesNear(StringRef file, ArrayRef<std::string> directories) {
  std::vector<std::string> modules;
  auto places = moduleDirectories(file);
  llvm::append_range(places, directories);
  for (const auto &directory : places) {
    std::error_code problem;
    for (llvm::sys::fs::directory_iterator it(directory, problem), end;
         !problem && it != end; it.increment(problem)) {
      auto name = llvm::sys::path::filename(it->path());
      if (name.consume_back(".ent") && name != llvm::sys::path::stem(file))
        modules.push_back(name.str());
    }
  }
  llvm::sort(modules);
  modules.erase(llvm::unique(modules), modules.end());
  return modules;
}

/// Whether an error stands though a module is missing: it is about what was
/// found. Any other may only follow from what that module declares, as with
/// a name nobody knows or a buffer taken for a text.
static bool standsAlone(StringRef message) {
  return message.starts_with("cannot find module '") ||
         message.starts_with("there is no file '") ||
         message.contains("' has no field '") ||
         message.contains("' needs a value for '") ||
         message.contains("is not 'mut'") ||
         message == "operands have different types";
}

/// Run the front end over `text`, the contents of the file `path`. With an
/// `overlay`, for the workspace's index: what is declared and used, without
/// what only lowering finds. The index's threads do this side by side, which
/// LowerToLoops could not (it keeps what it is at in statics).
using Overlay = std::map<std::string, StringRef>;
Analysis analyze(StringRef path, StringRef text,
                 ArrayRef<std::string> directories, ProjectFiles &files,
                 const Overlay *overlay = nullptr, bool preview = false,
                 llvm::function_ref<bool()> abandoned = {}) {
  // (Between the steps: nobody waits for what a newer edit replaced.)
  auto given = [&] { return abandoned && abandoned(); };
  Analysis analysis;
  ModuleSearch search(files, path);
  MLIRContext context(overlay ? MLIRContext::Threading::DISABLED
                              : MLIRContext::Threading::ENABLED);
  // Remarks are answers to what the server asked (who waits for whom);
  // the rest is for the reader.
  llvm::StringMap<std::vector<std::string>> waits;
  // A file without `main` is a module for programs to import: which
  // entities there are, and what else writes what it reacts to, is theirs
  // to say, and no finding here.
  bool library = false;
  context.getDiagEngine().registerHandler([&](Diagnostic &diagnostic) {
    std::string message = diagnostic.str();
    if (library && diagnostic.getSeverity() == DiagnosticSeverity::Warning &&
        (StringRef(message).starts_with("matches no archetype") ||
         StringRef(message).contains(", but no system ")))
      return success();
    if (diagnostic.getSeverity() == DiagnosticSeverity::Remark) {
      StringRef rest = message;
      if (rest.consume_front("@") && rest.contains(" waits for "))
        waits[rest.split(' ').first].push_back(message);
      return success();
    }
    Finding finding{diagnostic.getSeverity(),
                    placeOf(diagnostic.getLocation()), std::move(message), {}};
    // Not the IR the compiler adds to what it reports about an op.
    for (Diagnostic &note : diagnostic.getNotes())
      if (!StringRef(note.str()).starts_with("see current operation"))
        finding.notes.push_back({placeOf(note.getLocation()), note.str()});
    // Once, though more than one pass may find it.
    for (const Finding &known : analysis.findings)
      if (known.message == finding.message &&
          known.place.file == finding.place.file &&
          known.place.line == finding.place.line &&
          known.place.column == finding.place.column)
        return success();
    analysis.findings.push_back(std::move(finding));
    return success();
  });

  auto parse = [&](StringRef source, SourceTypes &types) {
    if (overlay)
      types.overlay = [overlay](StringRef file) -> std::optional<StringRef> {
        auto it = overlay->find(file.str());
        if (it != overlay->end())
          return it->second;
        return {};
      };
    llvm::SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(source, path), llvm::SMLoc());
    ImportedFiles inputs;
    auto result = importEnt(
        sourceMgr, &context, directories,
        overlay && !preview && !types.diagnosticsOnly ? &inputs : nullptr,
        [&](StringRef name, StringRef importer, StringRef contents,
            ArrayRef<std::string> searched) {
          return search.find(name, importer, contents, searched);
        },
        // A module may leave capacities to the programs that import it.
        /*moduleCapacity=*/1024, &types);
    if (!inputs.sources.empty())
      analysis.modules = std::move(inputs.sources);
    types.overlay = {};
    return result;
  };
  auto module = parse(text, analysis.types);
  if (preview) {
    analysis.parsed = bool(module);
    return analysis;
  }
  if (!module) {
    // Rebuild from clean parser state. Only the original program may reach
    // verification or lowering. Bound work on every editor keystroke.
    // (Of what only follows from another error, more is passed over.)
    constexpr unsigned maxErrors = 8, maxAttempts = 16;
    std::string copy = text.str();
    SourceTypes retry;
    const SourceTypes *failed = &analysis.types;
    size_t previous = 0;
    std::optional<completion::Locals> original;
    llvm::StringSet<> dependent;
    std::map<std::string, std::string> standIns;
    bool missing = false;
    // (One attempt can say more than one, and the last is not looked at.)
    auto dropFollowing = [&](size_t from) {
      auto &findings = analysis.findings;
      findings.erase(std::remove_if(findings.begin() + from, findings.end(),
                                    [&](const Finding &finding) {
                                      return finding.severity ==
                                                 DiagnosticSeverity::Error &&
                                             finding.place.file == path &&
                                             !standsAlone(finding.message);
                                    }),
                     findings.end());
    };
    for (unsigned attempt = 1, errors = 1;
         errors < maxErrors && attempt < maxAttempts && !given(); ++attempt) {
      auto fresh = ArrayRef<Finding>(analysis.findings).drop_front(previous);
      auto error = llvm::find_if(fresh, [](const Finding &f) {
        return f.severity == DiagnosticSeverity::Error;
      });
      if (error == fresh.end() || error->place.file != path)
        break;
      size_t offset = 0;
      for (int line = 0; line < error->place.line; ++line) {
        auto newline = text.find('\n', offset);
        if (newline == StringRef::npos)
          break;
        offset = newline + 1;
      }
      offset += error->place.column;
      // Ignoring a failed initializer also hides its binding. A use
      // resolving to that binding in the original file is not a new error.
      bool cascade = dependent.contains(error->message) ||
                     (missing && !standsAlone(error->message));
      if (attempt > 1 &&
          StringRef(error->message).starts_with("unknown name '")) {
        if (!original)
          original.emplace().build(text, analysis.types);
        if (const auto *local = original->at(offset);
            local && copy[local->definition] == ' ')
          cascade = true;
      }
      // A module nobody finds: the one it is a misspelling of is read for
      // it, if there is one. Else what the file does not declare may be
      // that module's, and is no error to report.
      bool standsIn = false;
      if (StringRef(error->message).starts_with("cannot find module '")) {
        Lexer lexer(text.drop_front(offset));
        lexer.next();
        std::string name = lexer.next().spelling.str();
        std::vector<std::string> modules = modulesNear(path, directories);
        SmallVector<StringRef> choices(modules.begin(), modules.end());
        std::string other = closest(name, choices);
        auto imported = [&](const SourceScan::Word &word) {
          return word.name == other;
        };
        if (!other.empty() && llvm::none_of(scanEnt(text).imports, imported)) {
          standsIn = true;
          standIns[name] = other;
          dependent.insert("unknown module '" + name + "'; import it first");
        } else {
          missing = true;
        }
      }
      if (cascade)
        analysis.findings.erase(analysis.findings.begin() +
                                (error - analysis.findings.data()));
      else
        ++errors;
      if (missing)
        dropFollowing(previous);
      if (!standsIn && !maskFailure(copy, *failed, offset, dependent))
        break;
      previous = analysis.findings.size();
      retry = {};
      retry.diagnosticsOnly = true;
      retry.standIns = standIns;
      (void)parse(copy, retry);
      failed = &retry;
      // Preserve the first result for every original source location.
      analysis.types.bindings.merge(retry.bindings);
      analysis.types.expressions.merge(retry.expressions);
      analysis.types.receivers.merge(retry.receivers);
      analysis.types.unknownFields.merge(retry.unknownFields);
      analysis.types.requiredFields.merge(retry.requiredFields);
    }
    if (missing)
      dropFollowing(previous);
    llvm::StringSet<> visited;
    SmallString<256> real;
    if (!llvm::sys::fs::real_path(path, real))
      visited.insert(real);
    scanProgram(path, text, /*module=*/"", directories, search, visited,
                analysis.declarations);
  }
  for (ModuleSearch::Guess &guess : search.guesses)
    analysis.findings.push_back({DiagnosticSeverity::Remark,
                                 std::move(guess.place),
                                 std::move(guess.message),
                                 {}});
  if (!module || given())
    return analysis;
  analysis.parsed = true;
  library = module->getOps<MainOp>().empty();

  // What scheduling and lowering say, on a copy: they take the program
  // apart.
  {
    OwningOpRef<ModuleOp> copy(cast<ModuleOp>(module->getOperation()->clone()));
    PassManager schedule(&context), lower(&context);
    schedule.addPass(createEntSchedule(EntScheduleOptions{/*explain=*/true}));
    lower.addPass(createEntLowerToLoops());
    if (succeeded(schedule.run(*copy)) && !overlay && !given())
      (void)lower.run(*copy);
  }
  if (given())
    return analysis;

  bool inferred = succeeded(inferArchetypes(*module));
  SmallVector<ArchetypeOp> archetypes(module->getOps<ArchetypeOp>());
  StampPlan stamps;
  if (inferred)
    stamps = StampPlan::compute(*module);
  for (Operation &op : module->getOps()) {
    auto [keyword, kind] = describe(&op);
    if (keyword.empty())
      continue;
    Declaration declaration;
    declaration.keyword = keyword;
    declaration.kind = kind;
    declaration.place = placeOf(op.getLoc());
    if (declaration.place.file == "<ent test driver>" || op.hasAttr("ent.test_step"))
      continue;
    if (auto title = op.getAttrOfType<StringAttr>("ent.test_name")) {
      declaration.symbol = title.getValue().str();
      declaration.keyword = op.hasAttr("ent.property") ? "property" : "test";
      analysis.tests.push_back(std::move(declaration));
      continue;
    }
    if (auto name = op.getAttrOfType<StringAttr>(
            SymbolTable::getSymbolAttrName()))
      declaration.symbol = name.getValue().str();
    else
      declaration.symbol = "main";
    // An archetype the compiler made up has no place in the source.
    if (declaration.place.file.empty())
      continue;
    if (inferred && isa<SystemOp, ExternOp>(op)) {
      SystemAccess access = computeAccess(&op, archetypes, &stamps);
      auto collect = [](const auto &columns, auto &result) {
        for (auto [archetype, component, field] : columns)
          if (!component.getValue().empty())
            result.emplace(component.getValue().str(), field.getValue().str());
      };
      collect(access.reads, declaration.reads);
      collect(access.writes, declaration.writes);
      // A standalone module may have no concrete archetypes. Preserve
      // typed source accesses independently of the scheduler's columns.
      op.walk([&](Operation *nested) {
        auto record = [&](auto field, auto &columns) {
          if (auto ref = dyn_cast<RefType>(field.getRef().getType()))
            columns.emplace(ref.getComponent().getValue().str(),
                            field.getFieldAttr().getValue().str());
        };
        if (auto get = dyn_cast<GetOp>(nested))
          record(get, declaration.reads);
        if (auto set = dyn_cast<SetOp>(nested))
          record(set, declaration.writes);
        auto membership = [&](FlatSymbolRefAttr component, StringRef role) {
          declaration.membership.emplace(component.getValue().str(),role.str());
        };
        if (auto query = dyn_cast<QueryOp>(nested)) {
          for (auto component : query.getRequired())
            membership(component, "Queries");
          for (auto component : query.getWithout())
            membership(component, "Without");
          for (auto &group : query.getAnyGroups())
            for (auto component : group)
              membership(component, "Any of");
        }
        if (auto each = dyn_cast<EachOp>(nested)) {
          for (auto component : each.getRequired())
            membership(component, "Queries");
          for (auto component : each.getExcluded())
            membership(component, "Without");
        }
        if (isa<AddOp,RemoveOp>(nested))
          membership(cast<FlatSymbolRefAttr>(nested->getAttr("component")),
                     isa<AddOp>(nested) ? "Added by" : "Removed by");
      });
      if (access.opaqueOp == &op) {
        declaration.access = "Declares no access, so it conflicts with every "
                             "other system.";
      } else {
        declaration.access = "**reads** " + summarize(access.reads, false) +
                             "\n\n**writes** " +
                             summarize(access.writes, true);
        if (access.isOpaque()) {
          Place where = placeOf(access.opaqueOp->getLoc());
          declaration.access +=
              ("\n\nActs on the outside (" +
               llvm::sys::path::filename(where.file) + ":" +
               Twine(where.line + 1) +
               "), so it keeps its place among all other systems.")
                  .str();
        }
      }
      auto waiting = waits.find(declaration.symbol);
      if (waiting != waits.end())
        declaration.waits = waiting->second;
    }
    analysis.declarations.push_back(std::move(declaration));
  }
  return analysis;
}

//===----------------------------------------------------------------------===//
// Source text
//===----------------------------------------------------------------------===//

std::vector<StringRef> linesOf(StringRef text) {
  std::vector<StringRef> lines;
  while (true) {
    auto [line, rest] = text.split('\n');
    lines.push_back(line.rtrim('\r'));
    if (rest.empty() && !text.contains('\n'))
      break;
    text = rest;
  }
  return lines;
}

bool isNameChar(char c) { return llvm::isAlnum(c) || c == '_'; }

/// The name at a column of a line, with its module if written `m::Name`,
/// and the columns it spans.
struct Word {
  std::string name;
  int begin = 0, end = 0;
};
std::optional<Word> wordAt(StringRef line, int column) {
  int size = line.size();
  if (column > size)
    return std::nullopt;
  int begin = column, end = column;
  while (begin > 0 && isNameChar(line[begin - 1]))
    --begin;
  while (end < size && isNameChar(line[end]))
    ++end;
  if (begin == end || llvm::isDigit(line[begin]))
    return std::nullopt;
  Word word{line.substr(begin, end - begin).str(), begin, end};
  // `m::Name`: the module belongs to the name, whichever part is pointed at.
  if (begin >= 2 && line.substr(begin - 2, 2) == "::") {
    int start = begin - 2;
    while (start > 0 && isNameChar(line[start - 1]))
      --start;
    word.name = line.substr(start, begin - 2 - start).str() + "." + word.name;
  }
  return word;
}

/// The comment right above a declaration and the declaration itself: up
/// to its body for what has one, whole for the rest.
std::pair<std::string, std::string> excerpt(const std::vector<StringRef> &lines,
                                            const Declaration &declaration,
                                            int line) {
  if (unsigned(line) >= lines.size())
    return {};
  std::string comment;
  int first = line;
  while (first > 0 && lines[first - 1].ltrim().starts_with("//"))
    --first;
  for (int i = first; i < line; ++i) {
    StringRef text = lines[i].ltrim().drop_front(2);
    text.consume_front(" ");
    comment += text.str() + "\n";
  }
  bool hasBody =
      declaration.keyword == "system" || declaration.keyword == "fn" ||
      declaration.keyword == "schedule" || declaration.keyword == "main";
  std::string code;
  int depth = 0;
  for (int i = line, e = std::min<int>(lines.size(), line + 40); i < e; ++i) {
    StringRef text = lines[i];
    bool done = false;
    size_t taken = 0;
    for (; taken < text.size() && !done; ++taken) {
      char c = text[taken];
      if (c == '/' && text.substr(taken).starts_with("//"))
        break;
      if (c == '(' || c == '[')
        ++depth;
      else if (c == ')' || c == ']')
        --depth;
      else if (c == '{') {
        if (hasBody && depth == 0)
          done = true;
        else
          ++depth;
      } else if (c == '}')
        --depth;
    }
    if (done) {
      code += text.substr(0, taken - 1).rtrim().str();
      break;
    }
    code += text.rtrim().str();
    if (depth <= 0 && !(i + 1 < e && lines[i + 1].ltrim().starts_with("->")))
      break;
    code += "\n";
  }
  return {comment, code};
}

/// The name of a declaration as the source writes it.
StringRef written(const Declaration &declaration) {
  StringRef symbol = declaration.symbol;
  return symbol.contains('.') ? symbol.rsplit('.').second : symbol;
}

/// Use the same opening comment, indented examples and adjacent declaration
/// comments as ent doc. Keep this data local to a request so an edited module
/// can supply its new description without rebuilding the program.
struct SourceDocs {
  std::string storage;
  std::vector<StringRef> lines;
  std::vector<std::string> paragraphs, examples;
  llvm::StringMap<size_t> exampleFor;
  llvm::StringMap<int> openLines;

  int lineOf(const Declaration &decl) const {
    auto it = openLines.find(written(decl));
    return it == openLines.end() ? decl.place.line : it->second;
  }

  auto entry(const Declaration &decl) const {
    return excerpt(lines, decl, lineOf(decl));
  }

  void read(std::vector<StringRef> source) {
    lines = std::move(source);
    std::string block;
    auto finish = [&] {
      if (block.empty())
        return;
      if (StringRef(block).starts_with("  ")) {
        std::string example;
        StringRef rest = block;
        while (!rest.empty()) {
          auto [line, next] = rest.split('\n');
          line.consume_front("  ");
          example += line.str() + "\n";
          rest = next;
        }
        Lexer lexer(example);
        for (Token t = lexer.next(); !t.is(Token::Eof); t = lexer.next()) {
          if (!t.is(Token::Identifier))
            continue;
          auto name = t.spelling;
          if (name.contains("::"))
            name = name.split("::").second;
          exampleFor.try_emplace(name, examples.size());
        }
        examples.push_back(std::move(example));
      } else {
        paragraphs.push_back(block);
      }
      block.clear();
    };
    for (StringRef line : lines) {
      if (!line.consume_front("//"))
        break;
      line.consume_front(" ");
      if (line.trim().empty())
        finish();
      else
        block += line.rtrim().str() + "\n";
    }
    finish();
  }

  std::string example(StringRef name) const {
    auto it = exampleFor.find(name);
    if (examples.empty() || (!name.empty() && it == exampleFor.end()))
      return {};
    return "**Example**\n\n```ent\n" + examples[name.empty() ? 0 : it->second] +
           "```\n";
  }

  std::string module(StringRef name) const {
    std::string text = "```ent\nimport " + name.str() + "\n```\n\n";
    if (!paragraphs.empty())
      text += paragraphs.front() + "\n";
    return text + example({});
  }

  std::string description(const Declaration &decl, StringRef comment) const {
    StringRef name = written(decl);
    std::string text;
    StringRef symbol = decl.symbol;
    if (symbol.contains('.'))
      text = ("From the module `" + symbol.rsplit('.').first + "`.\n\n").str();
    if (!comment.empty()) {
      text += comment.str() + "\n";
    } else if (symbol.contains('.')) {
      for (const auto &paragraph : paragraphs)
        if (StringRef(paragraph).contains(("`" + name + "`").str())) {
          text += paragraph + "\n";
          break;
        }
    }
    if (symbol.contains('.'))
      text += example(name);
    return text;
  }

  std::string field(const Declaration &owner, StringRef name) const {
    auto [comment, code] = entry(owner);
    bool cases = owner.keyword == "enum";
    for (auto member : completion::members(code, cases)) {
      if (member.name != name)
        continue;
      std::string label = (written(owner) + "." + name).str();
      if (!cases)
        label += ": " + member.type.str();
      // Prefer a nearby field comment to the record's general description.
      int line =
          lineOf(owner) + StringRef(code)
                              .take_front(member.name.begin() - code.data())
                              .count('\n');
      if (line > lineOf(owner) && lines[line - 1].ltrim().starts_with("//")) {
        comment = excerpt(lines, owner, line).first;
      } else {
        StringRef rest = comment;
        StringRef summary = rest.split("\n\n").first;
        while (!rest.empty()) {
          auto [part, tail] = rest.split("\n\n");
          if (part.contains(("`" + name + "`").str())) {
            summary = part;
            break;
          }
          rest = tail;
        }
        comment = summary.str();
        if (!comment.empty() && comment.back() != '\n')
          comment += "\n";
      }
      return "```ent\n" + label + "\n```\n" + description(owner, comment);
    }
    return {};
  }

  std::string symbol(const Declaration &decl) const {
    auto [comment, code] = entry(decl);
    std::string text;
    if (!code.empty())
      text = "```ent\n" + code + "\n```\n";
    return text + description(decl, comment);
  }
};

static llvm::json::Object markdown(std::string value) {
  return llvm::json::Object{{"kind", "markdown"}, {"value", std::move(value)}};
}

//===----------------------------------------------------------------------===//
// The server
//===----------------------------------------------------------------------===//

struct Document {
  std::string path, text;
  int64_t version = 0;
  Analysis latest;
  completion::Locals locals;
  std::vector<size_t> starts;
  /// What there is to find. While the file does not parse: what its words
  /// say, with what the systems were last known to read and write.
  std::vector<Declaration> declarations;
};

/// What the editor says first: of that, the folders that are open. (LLVM's
/// InitializeParams leaves them out.)
struct OpenFolders {
  std::vector<std::string> folders;
};

bool fromJSON(const llvm::json::Value &value, OpenFolders &result,
              llvm::json::Path) {
  const llvm::json::Object *params = value.getAsObject();
  if (!params)
    return true;
  auto add = [&](std::optional<StringRef> text) {
    if (!text)
      return;
    llvm::Expected<lsp::URIForFile> uri = lsp::URIForFile::fromURI(*text);
    if (!uri)
      return llvm::consumeError(uri.takeError());
    StringRef folder = uri->file();
    if (folder.size() > 1)
      folder = folder.rtrim('/');
    if (!folder.empty())
      result.folders.push_back(folder.str());
  };
  if (const llvm::json::Array *folders = params->getArray("workspaceFolders"))
    for (const llvm::json::Value &folder : *folders)
      if (const llvm::json::Object *object = folder.getAsObject())
        add(object->getString("uri"));
  if (result.folders.empty())
    add(params->getString("rootUri"));
  return true;
}

struct HintParams {
  lsp::TextDocumentIdentifier textDocument;
  lsp::Range range;
};
bool fromJSON(const llvm::json::Value &value, HintParams &params,
              llvm::json::Path path) {
  llvm::json::ObjectMapper mapper(value, path);
  return mapper && mapper.map("textDocument", params.textDocument) &&
         mapper.map("range", params.range);
}

static constexpr const char *semanticKinds[] = {
    "namespace", "struct", "enum", "enumMember", "property", "function",
    "method", "event", "parameter", "variable", "type", "class"};

struct FormatParams {
  lsp::TextDocumentIdentifier textDocument;
  unsigned width = 2;
  char fill = ' ';
};

bool fromJSON(const llvm::json::Value &value, FormatParams &params,
              llvm::json::Path path) {
  llvm::json::ObjectMapper mapper(value, path);
  if (!mapper || !mapper.map("textDocument", params.textDocument))
    return false;
  if (auto *options = value.getAsObject()->getObject("options")) {
    if (!options->getBoolean("insertSpaces").value_or(true)) {
      params.width = 1;
      params.fill = '\t';
    } else {
      params.width = std::clamp<int64_t>(options->getInteger("tabSize").value_or(2), 1, 16);
    }
  }
  return true;
}

struct RenameParams : lsp::TextDocumentPositionParams {
  std::string newName;
};

bool fromJSON(const llvm::json::Value &value, RenameParams &params, llvm::json::Path path) {
  llvm::json::ObjectMapper mapper(value, path);
  return mapper && mapper.map("textDocument", params.textDocument) &&
         mapper.map("position", params.position) && mapper.map("newName", params.newName);
}

static int utf16Length(StringRef text);

static std::string coverageHash(StringRef text) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)), true);
}

// Editor tasks run in a separate process. Watch only their atomically
// replaced reports, keeping analysis and the server's documents on the
// request thread. Diagnostics always include the last compiler findings.
class Coverage {
  struct Snapshot {
    lsp::PublishDiagnosticsParams diagnostics;
    std::string path, hash;
    std::vector<lsp::Range> ranges;
  };
  struct Report {
    llvm::sys::TimePoint<> modified{};
    struct Miss {
      unsigned row;
      std::string message;
    };
    llvm::StringMap<std::pair<std::string, std::vector<Miss>>> files;
  };
  std::map<std::string, Report> reports;
  std::map<std::string, Snapshot> snapshots;
  std::mutex mutex;
  std::condition_variable wake;
  bool stopping = false;
  std::thread worker;

  static bool refresh(StringRef path, Report &report) {
    llvm::sys::fs::file_status status;
    auto modified = llvm::sys::fs::status(path, status)
                        ? llvm::sys::TimePoint<>()
                        : status.getLastModificationTime();
    if (modified == report.modified)
      return false;
    report.modified = modified;
    report.files.clear();
    auto data = llvm::MemoryBuffer::getFile(path);
    if (!data)
      return true;
    auto json = llvm::json::parse((*data)->getBuffer());
    if (!json) {
      llvm::consumeError(json.takeError());
      return true;
    }
    auto *root = json->getAsObject();
    auto *files = root ? root->getArray("files") : nullptr;
    if (!files)
      return true;
    for (auto &value : *files) {
      auto *file = value.getAsObject();
      if (!file || !file->getString("file") || !file->getString("sha256") ||
          !file->getArray("missed"))
        continue;
      auto &entry = report.files[*file->getString("file")];
      entry.first = file->getString("sha256")->str();
      for (auto &line : *file->getArray("missed"))
        if (auto n = line.getAsInteger(); n && *n > 0 && *n <= INT_MAX)
          entry.second.push_back({unsigned(*n - 1), "Line not reached by the selected tests"});
      if (auto *branches = file->getArray("branches"))
        for (auto &value : *branches) {
          auto *branch = value.getAsObject();
          if (!branch)
            continue;
          auto line = branch->getInteger("line");
          auto column = branch->getInteger("column");
          if (!line || *line <= 0 || *line > INT_MAX || !column)
            continue;
          for (StringRef arm : {"true", "false"})
            if (branch->getBoolean(arm) == false)
              entry.second.push_back({unsigned(*line - 1),
                  (arm + " branch not taken at column " + Twine(*column)).str()});
        }
    }
    return true;
  }

  void send(const Snapshot &snapshot) {
    auto params = snapshot.diagnostics;
    for (const auto &report : reports) {
      auto &files = report.second.files;
      auto it = files.find(snapshot.path);
      if (it == files.end() || it->second.first != snapshot.hash)
        continue;
      for (const auto &[row, message] : it->second.second) {
        if (row >= snapshot.ranges.size())
          continue;
        auto &diagnostic = params.diagnostics.emplace_back();
        diagnostic.source = "ent-lang coverage";
        diagnostic.message = message;
        diagnostic.severity = lsp::DiagnosticSeverity::Warning;
        diagnostic.range = snapshot.ranges[row];
      }
      break;
    }
    publish(params);
  }

public:
  lsp::OutgoingNotification<lsp::PublishDiagnosticsParams> publish;
  void start(ArrayRef<std::string> folders) {
    if (folders.empty() || worker.joinable())
      return;
    llvm::SmallString<256> base;
    if (auto *custom = std::getenv("ENT_CACHE"); custom && *custom)
      base = custom;
    else {
      if (auto *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg)
        base = xdg;
      else {
        if (!llvm::sys::path::home_directory(base))
          return;
        llvm::sys::path::append(base, ".cache");
      }
      llvm::sys::path::append(base, "ent");
    }
    for (auto &folder : folders) {
      llvm::SmallString<256> real, path(base);
      if (llvm::sys::fs::real_path(folder, real))
        continue;
      llvm::sys::path::append(path, "coverage", coverageHash(real) + ".json");
      refresh(path, reports[path.str().str()]);
    }
    if (!reports.empty())
      worker = std::thread([this] {
        std::unique_lock<std::mutex> lock(mutex);
        while (!wake.wait_for(lock, std::chrono::milliseconds(500),
                              [this] { return stopping; })) {
          bool changed = false;
          for (auto &report : reports)
            changed |= refresh(report.first, report.second);
          if (changed)
            for (auto &entry : snapshots)
              send(entry.second);
        }
      });
  }
  void update(lsp::PublishDiagnosticsParams params, const Document &doc) {
    if (reports.empty())
      return publish(params);
    auto file = params.uri.file().str();
    llvm::SmallString<256> real;
    llvm::sys::fs::real_path(file, real);
    Snapshot snapshot{std::move(params), real.str().str(), coverageHash(doc.text), {}};
    for (size_t start : doc.starts) {
      StringRef line = StringRef(doc.text).substr(start).split('\n').first.rtrim();
      int row = snapshot.ranges.size();
      int column = line.size() - line.ltrim(" \t").size();
      snapshot.ranges.emplace_back(lsp::Position(row, column),
                                   lsp::Position(row, utf16Length(line)));
    }
    std::lock_guard<std::mutex> lock(mutex);
    send(snapshots.insert_or_assign(file, std::move(snapshot)).first->second);
  }
  void close(const lsp::URIForFile &uri) {
    std::lock_guard<std::mutex> lock(mutex);
    snapshots.erase(uri.file().str());
    publish(lsp::PublishDiagnosticsParams(uri, 0));
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
    }
    wake.notify_all();
    if (worker.joinable())
      worker.join();
  }
  ~Coverage() { stop(); }
};

struct ReferenceParams : lsp::TextDocumentPositionParams {
  bool includeDeclaration = false;
};
bool fromJSON(const llvm::json::Value &value, ReferenceParams &params,
              llvm::json::Path path) {
  llvm::json::ObjectMapper mapper(value, path);
  if (!mapper || !mapper.map("textDocument", params.textDocument) ||
      !mapper.map("position", params.position))
    return false;
  if (auto *ctx = value.getAsObject()->getObject("context"))
    params.includeDeclaration = ctx->getBoolean("includeDeclaration").value_or(false);
  return true;
}
struct SymbolQuery { std::string query; };
bool fromJSON(const llvm::json::Value &value, SymbolQuery &params,
              llvm::json::Path path) {
  llvm::json::ObjectMapper mapper(value, path);
  return mapper && mapper.map("query", params.query);
}
#include "Workspace.h"

class Server {
public:
  Server(std::vector<std::string> directories)
      : directories(std::move(directories)) {}
  ~Server() { stop(); }

  /// A handler, with what the server knows to itself.
  template <auto Method, typename Param> void locked(const Param &params) {
    std::lock_guard<std::mutex> lock(state);
    (this->*Method)(params);
  }
  template <auto Method, typename Param, typename Result>
  void answer(const Param &params, lsp::Callback<Result> reply) {
    std::lock_guard<std::mutex> lock(state);
    (this->*Method)(params, std::move(reply));
  }
  /// One that is asked at every key: by what the compiler says if that is
  /// there soon, else by what it said before the edit (see `carry`).
  template <auto Method, typename Param, typename Result>
  void answerSoon(const Param &params, lsp::Callback<Result> reply) {
    std::unique_lock<std::mutex> lock(state);
    settled.wait_for(lock, std::chrono::milliseconds(50), [&] {
      auto edit = edits.find(params.textDocument.uri.file());
      return edit == edits.end() || edit->second.settled;
    });
    (this->*Method)(params, std::move(reply));
  }
  /// One that needs what the compiler says of the text as it is: answers
  /// when that is there, and the messages after it are read meanwhile.
  template <auto Method, typename Param, typename Result>
  void whenSettled(const Param &params, lsp::Callback<Result> reply) {
    std::lock_guard<std::mutex> lock(state);
    auto edit = edits.find(params.textDocument.uri.file());
    if (edit == edits.end() || edit->second.settled)
      return (this->*Method)(params, std::move(reply));
    // The outline is of the whole file; the others ask about a place in it,
    // which is another after the next edit.
    bool whole = std::is_same_v<Param, lsp::DocumentSymbolParams>;
    edit->second.waiting.push_back(
        {whole, [this, params, reply = std::move(reply)](bool settled) mutable {
           if (settled)
             return (this->*Method)(params, std::move(reply));
           reply(llvm::make_error<lsp::LSPError>(
               "the document was changed", lsp::ErrorCode::ContentModified));
         }});
  }

  void onInitialize(const OpenFolders &params,
                    lsp::Callback<llvm::json::Value> reply);
  void onInitialized(const lsp::InitializedParams &) {}
  void onShutdown(const lsp::NoParams &, lsp::Callback<std::nullptr_t> reply) {
    stop();
    coverage.stop();
    shutdownRequested = true;
    reply(nullptr);
  }
  void onOpen(const lsp::DidOpenTextDocumentParams &params);
  void onChange(const lsp::DidChangeTextDocumentParams &params);
  void onClose(const lsp::DidCloseTextDocumentParams &params);
  void onSignature(const lsp::TextDocumentPositionParams &params,
                   lsp::Callback<llvm::json::Value> reply);
  void onHints(const HintParams &, lsp::Callback<llvm::json::Value>);
  void onTokens(const lsp::DocumentSymbolParams &, lsp::Callback<llvm::json::Value>);
  void onCompletion(const lsp::TextDocumentPositionParams &params,
                    lsp::Callback<llvm::json::Value> reply);
  void onFormatting(const FormatParams &params,
                    lsp::Callback<std::vector<lsp::TextEdit>> reply);
  void onSymbols(const lsp::DocumentSymbolParams &params,
                 lsp::Callback<std::vector<lsp::DocumentSymbol>> reply);
  void onImplementation(const lsp::TextDocumentPositionParams &, lsp::Callback<std::vector<lsp::Location>>);
  void onReferences(const ReferenceParams &, lsp::Callback<std::vector<lsp::Location>>);
  void onWorkspaceSymbols(const SymbolQuery &, lsp::Callback<llvm::json::Value>);
  void onPrepareRename(const lsp::TextDocumentPositionParams &params,
                       lsp::Callback<llvm::json::Value> reply);
  void onCodeAction(const lsp::CodeActionParams &params,
                    lsp::Callback<std::vector<lsp::CodeAction>> reply);
  void onRename(const RenameParams &params, lsp::Callback<lsp::WorkspaceEdit> reply);
  std::optional<lsp::Location> fieldDefinition(const Document &doc,
                                              const lsp::URIForFile &uri, size_t pos);
  void onDefinition(const lsp::TextDocumentPositionParams &params,
                    lsp::Callback<std::vector<lsp::Location>> reply);
  void onHover(const lsp::TextDocumentPositionParams &params,
               lsp::Callback<std::optional<lsp::Hover>> reply);

  /// For a handler that found something not there yet (Workspace::ready):
  /// it is called again when it is, and the messages after it are read
  /// meanwhile. `state` is held.
  template <auto Method, typename Param, typename Result>
  void again(const Param &params, lsp::Callback<Result> reply) {
    later.push_back(
        {params.textDocument.uri.file().str(), std::move(workspace.ready),
         [this, params, reply = std::move(reply)](bool there) mutable {
           if (there)
             return (this->*Method)(params, std::move(reply));
           reply(llvm::make_error<lsp::LSPError>(
               "the document was changed", lsp::ErrorCode::ContentModified));
         }});
    if (!resumer.joinable())
      resumer = std::thread([this] { resume(); });
  }

  /// Hover answers with all there is, however long it takes (for tests).
  void waitForIndex() { workspace.patient = true; }

  Coverage coverage;
  bool shutdownRequested = false;

private:
  void readDocs(SourceDocs &docs, StringRef file, StringRef path,
                const Document &doc);
  /// The text of a document is another, and was `before`: have it analyzed.
  void update(const lsp::URIForFile &uri, int64_t version, StringRef before);
  void publish(const lsp::URIForFile &uri, const Document &document);
  void analyzeEdits();
  void stop();
  const Declaration *find(const Document &document,
                          const lsp::TextDocumentPositionParams &params,
                          Word &word);
  std::vector<StringRef> sourceOf(StringRef file, StringRef documentFile,
                                  const Document &document,
                                  std::string &storage);

  std::vector<std::string> directories;
  ProjectFiles files;
  llvm::StringMap<Document> documents;
  Workspace workspace{files, documents, directories};

  /// The analysis of a large program takes longer than a key. It is done on
  /// one thread of its own (LowerToLoops allows for one), on a copy, of the
  /// newest text only; `state` guards all of the above meanwhile.
  struct Waiting {
    bool acrossEdits;
    llvm::unique_function<void(bool)> run;
  };
  struct Edit {
    lsp::URIForFile uri;
    bool settled = true;
    /// Set when there is a newer text than the one being analyzed.
    std::shared_ptr<std::atomic<bool>> outdated;
    std::vector<Waiting> waiting;
  };
  static void giveUp(Edit &edit, bool all);
  /// Requests that wait for the index, of any of the documents.
  struct Later {
    std::string file;
    std::function<bool()> ready;
    llvm::unique_function<void(bool)> run;
  };
  std::vector<Later> later;
  std::thread resumer;
  void resume();
  /// The document of these was changed or closed; of all, if none is given.
  void giveUpLater(StringRef file = {});
  std::mutex state;
  std::condition_variable edited, settled;
  llvm::StringMap<Edit> edits;
  std::deque<std::string> queue;
  std::thread analyzer;
  bool stopping = false;
};

lsp::Range rangeAt(const Place &place, int length = 0) {
  return lsp::Range(lsp::Position(place.line, place.column),
                    lsp::Position(place.line, place.column + length));
}

std::optional<lsp::Location> locationOf(const Place &place, int length = 0) {
  SmallString<256> path(place.file);
  llvm::sys::fs::make_absolute(path);
  llvm::Expected<lsp::URIForFile> uri = lsp::URIForFile::fromFile(path);
  if (!uri) {
    llvm::consumeError(uri.takeError());
    return std::nullopt;
  }
  return lsp::Location(*uri, rangeAt(place, length));
}

void Server::onInitialize(const OpenFolders &params,
                          lsp::Callback<llvm::json::Value> reply) {
  files.folders = params.folders;
  coverage.start(params.folders);
  llvm::json::Object capabilities{
      {"textDocumentSync",
       llvm::json::Object{
           {"openClose", true},
           {"change", int(lsp::TextDocumentSyncKind::Incremental)},
           {"save", true},
       }},
      {"completionProvider", llvm::json::Object{{"triggerCharacters", llvm::json::Array{":", "."}}}},
      {"signatureHelpProvider", llvm::json::Object{{"triggerCharacters", llvm::json::Array{"(", ","}}}},
      {"documentFormattingProvider", true},
      {"documentSymbolProvider", true},
      {"codeActionProvider", llvm::json::Object{
          {"codeActionKinds", llvm::json::Array{"quickfix", "source.organizeImports"}}}},
      {"inlayHintProvider", true},
      {"semanticTokensProvider", llvm::json::Object{
          {"full", true},
          {"legend", llvm::json::Object{
              {"tokenTypes", llvm::json::Array(semanticKinds)},
              {"tokenModifiers", llvm::json::Array{"declaration", "readonly"}}}}}},
      {"definitionProvider", true},
      {"referencesProvider", true},
      {"implementationProvider", true},
      {"workspaceSymbolProvider", true},
      {"hoverProvider", true},
      {"renameProvider", llvm::json::Object{{"prepareProvider", true}}},
  };
  reply(llvm::json::Object{
      {"serverInfo",
       llvm::json::Object{{"name", "ent-lsp"}, {"version", "0.1"}}},
      {"capabilities", std::move(capabilities)}});
}

static lsp::Range sourceRange(const Document &, size_t, size_t);

/// The visible modules that declare this name as one of these kinds. Respect
/// search order for modules that shadow one another.
static std::vector<std::string> importsFor(StringRef path, StringRef word,
                                           ArrayRef<StringRef> kinds,
                                           ArrayRef<std::string> directories) {
  auto dirs = moduleDirectories(path);
  llvm::append_range(dirs, directories);
  llvm::StringSet<> seen;
  seen.insert(llvm::sys::path::stem(path));
  std::vector<std::string> result;
  for (const auto &dir : dirs) {
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(dir, ec), end; !ec && it != end;
         it.increment(ec)) {
      auto name = llvm::sys::path::filename(it->path());
      if (!name.consume_back(".ent") || name.empty() ||
          llvm::isDigit(name[0]) || !llvm::all_of(name, isNameChar) ||
          !seen.insert(name).second ||
          !llvm::sys::fs::is_regular_file(it->path()))
        continue;
      auto buffer = llvm::MemoryBuffer::getFile(it->path());
      if (!buffer || !(*buffer)->getBuffer().contains(word))
        continue;
      for (const auto &decl : scanEnt((*buffer)->getBuffer()).declarations) {
        if (decl.name != word || !llvm::is_contained(kinds, decl.keyword))
          continue;
        result.push_back(name.str());
        break;
      }
    }
  }
  llvm::sort(result);
  return result;
}

static void explain(const Document &doc, Finding &finding,
                    ArrayRef<std::string> directories) {
  const Place &at = finding.place;
  if (unsigned(at.line) >= doc.starts.size())
    return;
  StringRef text = doc.text;
  size_t offset = doc.starts[at.line] + at.column;
  if (offset >= text.size())
    return;
  Lexer lexer(text.drop_front(offset));
  Token token = lexer.next();
  StringRef word = token.spelling;
  if (word.empty() || word.begin() != text.begin() + offset ||
      word.contains('\n'))
    return;
  finding.length = word.size();
  if (finding.severity != DiagnosticSeverity::Error)
    return;
  StringRef message = finding.message;
  const auto &required = doc.latest.types.requiredFields;
  if (auto it = required.find(offset); it != required.end()) {
    finding.help = "Supply these fields in the initializer: " + it->second;
  } else if (message.contains("with no capacity")) {
    finding.help = "Add 'capacity N' after a required component or "
                   "'default_capacity N' at the top level. Choose N for the "
                   "maximum entity count.";
  } else if (message == "a float cannot be used here") {
    finding.help = "Use an integer literal or an explicit conversion such as "
                   "'as i32' for an i32 target.";
  }
  if (token.kind != Token::Identifier)
    return;
  if (message.contains("is not 'mut': bind it as '")) {
    const auto *local = doc.locals.at(offset);
    if (!local || local->name != word)
      return;
    Lexer binding(text.drop_front(local->definition));
    if (binding.next().spelling != word || binding.next().kind != Token::Colon)
      return;
    Token type = binding.next();
    if (type.kind != Token::Identifier || type.spelling == "mut")
      return;
    finding.fix = Fix{size_t(type.spelling.begin() - text.begin()), 0, "mut ",
                      "Make '" + word.str() + "' mutable"};
    return;
  }

  // What a module declares that the file does not import: the `import` to
  // add, or where several have the name, which.
  const StringRef functions[] = {"fn", "proc", "extern fn", "extern proc"};
  auto suggestImport = [&](ArrayRef<StringRef> kinds) {
    auto modules = importsFor(at.file, word, kinds, directories);
    // (A name many modules have says nothing.)
    if (modules.empty() || modules.size() > 4)
      return false;
    if (modules.size() == 1) {
      auto newline = text.contains("\r\n") ? "\r\n" : "\n";
      finding.fix =
          Fix{0, 0, "import " + modules[0] + newline,
              "Import '" + modules[0] + "' for '" + word.str() + "'"};
      return true;
    }
    finding.help = "'" + word.str() + "' is in the modules '" +
                   llvm::join(modules, "', '") + "': import one of them";
    return true;
  };
  SmallVector<StringRef> choices;
  const auto &fields = doc.latest.types.unknownFields;
  if (auto it = fields.find(offset); it != fields.end()) {
    for (const auto &field : it->second.fields)
      choices.push_back(field.first);
  } else if (message.starts_with("unknown name '") ||
             message.starts_with("unknown component '") ||
             message.starts_with("unknown component or binding '")) {
    StringRef next = lexer.next().spelling;
    if (next == "::")
      return;
    bool name = message.starts_with("unknown name '");
    // (A statement that calls a proc no one declared is a name, too.)
    if (name && next == "(") {
      suggestImport(functions);
      return;
    }
    if (name ? suggestImport({"unique"}) : suggestImport({"component", "tag"}))
      return;
    if (name)
      return;
    for (const auto &decl : doc.declarations)
      if (decl.keyword == "component")
        choices.push_back(written(decl));
  }
  std::vector<std::string> modules;
  if (message.starts_with("cannot find module '")) {
    // (It is reported at the `import`.)
    if (word == "import") {
      word = lexer.next().spelling;
      offset = word.begin() - text.begin();
    }
    modules = modulesNear(at.file, directories);
    choices.append(modules.begin(), modules.end());
  } else if (message.starts_with("unknown schedule '") ||
             message.starts_with("unknown system '")) {
    bool schedule = message.starts_with("unknown schedule '");
    if (schedule ? suggestImport({"schedule"})
                 : suggestImport({"system", "extern system", "schedule"}))
      return;
    for (const auto &decl : doc.declarations)
      if (decl.keyword == "schedule" ||
          (!schedule && StringRef(decl.keyword).ends_with("system")))
        choices.push_back(written(decl));
  }
  if (message.starts_with("unknown function '")) {
    if (suggestImport(functions))
      return;
    for (const auto &decl : doc.declarations)
      if (llvm::is_contained(functions, decl.keyword))
        choices.push_back(written(decl));
  }
  auto name = closest(word, choices);
  if (!name.empty())
    finding.fix = Fix{offset, word.size(), name,
                      "Replace '" + word.str() + "' with '" + name + "'"};
}

static std::vector<size_t> startsOf(StringRef text) {
  std::vector<size_t> starts = {0};
  for (size_t i = 0; i < text.size(); ++i)
    if (text[i] == '\n')
      starts.push_back(i + 1);
  return starts;
}

/// What was found in the text `before` an edit, at its places in the text
/// there is now: what completion goes by until the edit is analyzed. What
/// was inside the edited part has no place any more.
static void carry(Document &document, StringRef before) {
  StringRef now = document.text;
  size_t most = std::min(before.size(), now.size()), head = 0, tail = 0;
  while (head < most && before[head] == now[head])
    ++head;
  while (tail < most - head &&
         before[before.size() - 1 - tail] == now[now.size() - 1 - tail])
    ++tail;
  auto moved = [&](size_t at) -> std::optional<size_t> {
    if (at < head)
      return at;
    if (at >= before.size() - tail)
      return at + now.size() - before.size();
    return std::nullopt;
  };
  auto carryMap = [&](auto &map) {
    std::remove_reference_t<decltype(map)> result;
    for (auto &[at, value] : map)
      if (auto place = moved(at))
        result.emplace(*place, std::move(value));
    map = std::move(result);
  };
  SourceTypes &types = document.latest.types;
  for (auto &[at, value] : types.bindings)
    value.visibleFrom = moved(value.visibleFrom).value_or(head);
  carryMap(types.bindings);
  carryMap(types.expressions);
  carryMap(types.receivers);
  carryMap(types.unknownFields);
  carryMap(types.requiredFields);
  std::vector<size_t> old = std::move(document.starts);
  document.starts = startsOf(now);
  auto carryPlace = [&](Place &place) {
    if (unsigned(place.line) >= old.size())
      return;
    size_t at = moved(old[place.line] + place.column).value_or(head);
    auto line = std::prev(llvm::upper_bound(document.starts, at));
    place.line = line - document.starts.begin();
    place.column = at - *line;
  };
  for (Declaration &declaration : document.declarations)
    if (declaration.place.file == document.path)
      carryPlace(declaration.place);
  for (Declaration &test : document.latest.tests)
    carryPlace(test.place);
  document.latest.findings.clear();
  document.locals = {};
}

static void analyzeDocument(Document &document, StringRef path,
                            ArrayRef<std::string> directories,
                            ProjectFiles &files,
                            llvm::function_ref<bool()> abandoned = {}) {
  document.path = path.str();
  document.latest = analyze(path, document.text, directories, files,
                            /*overlay=*/nullptr, /*preview=*/false, abandoned);
  if (abandoned && abandoned())
    return;
  document.locals.build(document.text, document.latest.types);
  document.starts = startsOf(document.text);
  std::vector<Declaration> known = std::move(document.declarations);
  document.declarations = std::move(document.latest.declarations);
  if (!document.latest.parsed) {
    llvm::StringMap<Declaration *> before;
    for (Declaration &declaration : known)
      before[declaration.symbol] = &declaration;
    for (Declaration &declaration : document.declarations)
      if (Declaration *old = before.lookup(declaration.symbol)) {
        declaration.access = std::move(old->access);
        declaration.waits = std::move(old->waits);
      }
  }

  for (auto &finding : document.latest.findings)
    if (finding.place.file == path)
      explain(document, finding, directories);
}

static int checkFile(StringRef path, ArrayRef<std::string> directories) {
  auto input = llvm::MemoryBuffer::getFile(path);
  if (!input) {
    llvm::errs() << path << ": " << input.getError().message() << '\n';
    return 1;
  }
  Document doc;
  doc.text = (*input)->getBuffer().str();
  ProjectFiles files;
  files.searchProject = false;
  analyzeDocument(doc, path, directories, files);
  bool errors = false;
  auto &out = llvm::errs();
  auto printPlace = [&](const Place &at) {
    out << (at.file.empty() ? path : StringRef(at.file)) << ':' << at.line + 1
        << ':' << at.column + 1 << ": ";
  };
  for (const Finding &finding : doc.latest.findings) {
    bool error = finding.severity == DiagnosticSeverity::Error;
    errors |= error;
    const Place &at = finding.place;
    printPlace(at);
    out << (error ? "error: " : "warning: ") << finding.message << '\n';
    if (at.file == path && unsigned(at.line) < doc.starts.size()) {
      StringRef line = StringRef(doc.text)
                           .drop_front(doc.starts[at.line])
                           .split('\n')
                           .first.rtrim("\r");
      out << line << '\n';
      for (char c : line.take_front(at.column))
        out << (c == '\t' ? '\t' : ' ');
      out << '^' << std::string(finding.length - 1, '~') << '\n';
    }
    for (const auto &[place, message] : finding.notes) {
      printPlace(place);
      out << "note: " << message << '\n';
    }
    if (finding.fix)
      out << "help: " << finding.fix->title << '\n';
    if (!finding.help.empty())
      out << "help: " << finding.help << '\n';
  }
  return errors ? 1 : 0;
}

#include "Editing.inc"

void Server::onCodeAction(const lsp::CodeActionParams &params,
                          lsp::Callback<std::vector<lsp::CodeAction>> reply) {
  std::vector<lsp::CodeAction> actions;
  auto it = documents.find(params.textDocument.uri.file());
  const auto &only = params.context.only;
  if (it == documents.end())
    return reply(std::move(actions));
  const Document &doc = it->second;
  if (only.empty() || llvm::is_contained(only, "source") ||
      llvm::is_contained(only, "source.organizeImports")) {
    auto edits = organizeImports(doc, documents);
    if (!edits.empty()) {
      auto &action = actions.emplace_back();
      action.kind = "source.organizeImports";
      action.title = "Organize imports";
      action.edit.emplace().changes[params.textDocument.uri.uri().str()] =
          std::move(edits);
    }
  }
  if (!only.empty() && !llvm::is_contained(only, "quickfix"))
    return reply(std::move(actions));
  for (const auto &finding : doc.latest.findings) {
    if (!finding.fix)
      continue;
    const auto &at = finding.place;
    auto range =
        sourceRange(doc, doc.starts[at.line] + at.column, finding.length);
    if (params.range.end < range.start || range.end < params.range.start)
      continue;
    const Fix &fix = *finding.fix;
    auto &action = actions.emplace_back();
    action.kind = "quickfix";
    action.title = fix.title;
    auto &changes = action.edit.emplace().changes;
    changes[params.textDocument.uri.uri().str()].push_back(
        {sourceRange(doc, fix.offset, fix.length), fix.replacement});
  }
  reply(std::move(actions));
}

void Server::giveUp(Edit &edit, bool all) {
  auto waiting = std::exchange(edit.waiting, {});
  for (Waiting &one : waiting)
    if (all || !one.acrossEdits)
      one.run(false);
    else
      edit.waiting.push_back(std::move(one));
}

void Server::giveUpLater(StringRef file) {
  std::vector<Later> kept;
  for (Later &one : std::exchange(later, {}))
    if (file.empty() || one.file == file)
      one.run(false);
    else
      kept.push_back(std::move(one));
  later = std::move(kept);
  if (later.empty())
    workspace.dropChecks();
}

void Server::resume() {
  uint64_t seen = 0;
  while (workspace.more(seen)) {
    std::lock_guard<std::mutex> lock(state);
    if (stopping)
      return;
    workspace.collect();
    // (One that is called may wait again, for something else.)
    for (Later &one : std::exchange(later, {}))
      if (one.ready())
        one.run(true);
      else
        later.push_back(std::move(one));
    if (later.empty())
      workspace.dropChecks();
  }
}

void Server::update(const lsp::URIForFile &uri, int64_t version,
                    StringRef before) {
  Document &document = documents[uri.file()];
  document.version = version;
  if (workspace.patient) {
    analyzeDocument(document, uri.file(), directories, files);
    return publish(uri, document);
  }
  carry(document, before);
  Edit &edit = edits[uri.file()];
  edit.uri = uri;
  edit.settled = false;
  if (edit.outdated)
    *edit.outdated = true;
  edit.outdated = std::make_shared<std::atomic<bool>>(false);
  giveUp(edit, /*all=*/false);
  giveUpLater(uri.file());
  if (!llvm::is_contained(queue, uri.file()))
    queue.push_back(uri.file().str());
  if (!analyzer.joinable())
    analyzer = std::thread([this] { analyzeEdits(); });
  edited.notify_one();
}

void Server::analyzeEdits() {
  std::unique_lock<std::mutex> lock(state);
  while (true) {
    edited.wait(lock, [&] { return stopping || !queue.empty(); });
    if (stopping)
      return;
    std::string path = std::move(queue.front());
    queue.pop_front();
    auto found = documents.find(path);
    auto edit = edits.find(path);
    if (found == documents.end() || edit == edits.end())
      continue;
    Document document;
    document.text = found->second.text;
    document.version = found->second.version;
    document.declarations = found->second.declarations;
    auto outdated = edit->second.outdated;
    lock.unlock();
    lsp::Logger::debug("analyze {0} version {1}", path, document.version);
    analyzeDocument(document, path, directories, files,
                    [&] { return outdated->load(); });
    lock.lock();
    // (The newer text, if there is one, is in the queue.)
    if (*outdated || stopping)
      continue;
    Document &current = documents[path];
    current = std::move(document);
    Edit &done = edits.find(path)->second;
    done.settled = true;
    publish(done.uri, current);
    for (Waiting &one : std::exchange(done.waiting, {}))
      one.run(true);
    settled.notify_all();
  }
}

void Server::stop() {
  {
    std::lock_guard<std::mutex> lock(state);
    stopping = true;
    for (auto &edit : edits) {
      if (edit.second.outdated)
        *edit.second.outdated = true;
      giveUp(edit.second, /*all=*/true);
    }
    giveUpLater();
  }
  workspace.quit();
  if (resumer.joinable())
    resumer.join();
  edited.notify_all();
  if (analyzer.joinable())
    analyzer.join();
}

void Server::publish(const lsp::URIForFile &uri, const Document &document) {
  lsp::PublishDiagnosticsParams params(uri, document.version);
  for (const Finding &finding : document.latest.findings) {
    lsp::Diagnostic diagnostic;
    diagnostic.source = "ent";
    diagnostic.severity = finding.severity == DiagnosticSeverity::Error
                              ? lsp::DiagnosticSeverity::Error
                          : finding.severity == DiagnosticSeverity::Warning
                              ? lsp::DiagnosticSeverity::Warning
                              : lsp::DiagnosticSeverity::Information;
    diagnostic.message = finding.message;
    if (finding.fix)
      diagnostic.message += "\nhelp: " + finding.fix->title;
    if (!finding.help.empty())
      diagnostic.message += "\nhelp: " + finding.help;
    const Place &at = finding.place;
    if (at.file == uri.file() && unsigned(at.line) < document.starts.size()) {
      size_t pos =
          std::min(document.starts[at.line] + at.column, document.text.size());
      diagnostic.range = sourceRange(document, pos, finding.length);
    } else {
      // Found in a module this file imports: said at the top of this one.
      diagnostic.range = lsp::Range(lsp::Position(0, 0), lsp::Position(0, 1));
      if (!finding.place.file.empty())
        diagnostic.message =
            (llvm::sys::path::filename(finding.place.file) + ":" +
             Twine(finding.place.line + 1) + ": " + finding.message)
                .str();
    }
    for (const auto &[place, message] : finding.notes) {
      std::optional<lsp::Location> location = locationOf(place);
      if (!location)
        continue;
      if (!diagnostic.relatedInformation)
        diagnostic.relatedInformation.emplace();
      diagnostic.relatedInformation->emplace_back(*location, message);
    }
    params.diagnostics.push_back(std::move(diagnostic));
  }
  coverage.update(std::move(params), document);
}

void Server::onOpen(const lsp::DidOpenTextDocumentParams &params) {
  std::string &text = documents[params.textDocument.uri.file()].text;
  std::string before = std::exchange(text, params.textDocument.text);
  update(params.textDocument.uri, params.textDocument.version, before);
}

void Server::onChange(const lsp::DidChangeTextDocumentParams &params) {
  Document &document = documents[params.textDocument.uri.file()];
  std::string before = document.text;
  if (failed(lsp::TextDocumentContentChangeEvent::applyTo(
          params.contentChanges, document.text)))
    lsp::Logger::error("a change to {0} could not be applied",
                       params.textDocument.uri.file());
  update(params.textDocument.uri, params.textDocument.version, before);
}

void Server::onClose(const lsp::DidCloseTextDocumentParams &params) {
  if (auto edit = edits.find(params.textDocument.uri.file());
      edit != edits.end()) {
    if (edit->second.outdated)
      *edit->second.outdated = true;
    giveUp(edit->second, /*all=*/true);
    edits.erase(edit);
  }
  giveUpLater(params.textDocument.uri.file());
  documents.erase(params.textDocument.uri.file());
  coverage.close(params.textDocument.uri);
}

void Server::onSymbols(const lsp::DocumentSymbolParams &params,
                       lsp::Callback<std::vector<lsp::DocumentSymbol>> reply) {
  std::vector<lsp::DocumentSymbol> symbols;
  auto found = documents.find(params.textDocument.uri.file());
  if (found == documents.end())
    return reply(std::move(symbols));
  const Document &document = found->second;
  int lastLine = std::max<int>(linesOf(document.text).size(), 1) - 1;
  // Its own, and not what the compiler makes of `world`; in the order they
  // stand in the file.
  std::vector<const Declaration *> own;
  for (const Declaration &declaration : document.declarations)
    if (declaration.place.file == params.textDocument.uri.file() &&
        declaration.symbol != "world_init")
      own.push_back(&declaration);
  for (const auto &test : document.latest.tests)
    own.push_back(&test);
  llvm::sort(own, [](const Declaration *a, const Declaration *b) {
    return std::tie(a->place.line, a->place.column) <
           std::tie(b->place.line, b->place.column);
  });
  for (const Declaration *declaration : own) {
    StringRef name = declaration->symbol == "world_setup"
                         ? StringRef("world")
                         : written(*declaration);
    if (declaration->keyword == "test" || declaration->keyword == "property")
      name = declaration->symbol;
    lsp::Range selection = rangeAt(declaration->place,
                                   declaration->keyword == "test" ? 4 :
                                   declaration->keyword == "property" ? 8 : name.size());
    symbols.emplace_back(name, declaration->kind, selection, selection);
    symbols.back().detail = declaration->keyword.str();
  }
  // A declaration lasts until the next one starts.
  std::vector<StringRef> lines = linesOf(document.text);
  for (size_t i = 0; i < symbols.size(); ++i) {
    int end = i + 1 < symbols.size()
                  ? symbols[i + 1].selectionRange.start.line - 1
                  : lastLine;
    end = std::max(end, symbols[i].selectionRange.end.line);
    symbols[i].range.start.character = 0;
    symbols[i].range.end = lsp::Position(
        end, std::max<int>(end < int(lines.size()) ? lines[end].size() : 0,
                           end == symbols[i].selectionRange.end.line
                               ? symbols[i].selectionRange.end.character
                               : 0));
  }
  reply(std::move(symbols));
}

/// The editor counts UTF-16 code units. The lexer counts bytes.
static StringRef beforeCursor(StringRef line, int units) {
  size_t end = 0;
  while (end < line.size() && units > 0) {
    unsigned char c = line[end++];
    units -= c >= 0xf0 ? 2 : 1;
    while (end < line.size() && (line[end] & 0xc0) == 0x80)
      ++end;
  }
  return line.take_front(end);
}

/// The declaration the name at a position stands for: this file's own
/// before an imported module's, a module's if the name says so.
const Declaration *Server::find(const Document &document,
                                const lsp::TextDocumentPositionParams &params,
                                Word &word) {
  std::vector<StringRef> lines = linesOf(document.text);
  if (unsigned(params.position.line) >= lines.size())
    return nullptr;
  StringRef line = lines[params.position.line];
  auto column = beforeCursor(line, params.position.character).size();
  if (column < line.size() && !isNameChar(line[column]) &&
      document.latest.types.expressions.count(
          document.starts[params.position.line] + column))
    return nullptr;
  std::optional<Word> at = wordAt(line, column);
  if (at && at->begin > 0 && line[at->begin - 1] == '.')
    return nullptr;
  if (!at)
    return nullptr;
  word = *at;
  const Declaration *imported = nullptr;
  for (const Declaration &declaration : document.declarations) {
    if (declaration.symbol == word.name)
      return &declaration;
    if (!imported && !StringRef(word.name).contains('.') &&
        StringRef(declaration.symbol).ends_with("." + word.name))
      imported = &declaration;
  }
  return imported;
}

static int utf16Length(StringRef text) {
  int units = 0;
  for (unsigned char c : text)
    if ((c & 0xc0) != 0x80)
      units += c >= 0xf0 ? 2 : 1;
  return units;
}

/// The compiler records byte offsets, LSP columns count UTF-16 units.
static lsp::Range sourceRange(const Document &doc, size_t pos, size_t length) {
  auto it = std::upper_bound(doc.starts.begin(), doc.starts.end(), pos);
  int row = it - doc.starts.begin() - 1;
  int column = utf16Length(StringRef(doc.text).slice(doc.starts[row], pos));
  int units = utf16Length(StringRef(doc.text).substr(pos, length));
  return lsp::Range({row, column}, {row, column + units});
}

static std::optional<size_t> nameOffset(const Document &doc,
                                        lsp::Position pos) {
  if (unsigned(pos.line) >= doc.starts.size() || pos.character < 0)
    return {};
  size_t start = doc.starts[pos.line];
  StringRef line = StringRef(doc.text).drop_front(start).split('\n').first;
  size_t column = beforeCursor(line, pos.character).size();
  if (column < line.size() && !isNameChar(line[column]) &&
      doc.latest.types.expressions.count(start + column))
    return {};
  while (column && isNameChar(line[column - 1]))
    --column;
  if (column == line.size() || !isNameChar(line[column]))
    return {};
  return start + column;
}

#include "Workspace.inc"

void Server::onPrepareRename(const lsp::TextDocumentPositionParams &params,
                             lsp::Callback<llvm::json::Value> reply) {
  auto found = documents.find(params.textDocument.uri.file());
  if (found != documents.end()) {
    const auto &doc = found->second;
    if (auto pos = nameOffset(doc, params.position)) {
      if (auto *local = doc.locals.at(*pos))
        return reply(lsp::toJSON(sourceRange(doc, *pos, local->name.size())));
      if (!workspace.prepare(params.textDocument.uri))
        return again<&Server::onPrepareRename>(params, std::move(reply));
      if (auto target = workspace.select(*pos))
        if (workspace.editable(*target))
          return reply(lsp::toJSON(sourceRange(doc, *pos, target->name().size())));
    }
  }
  reply(llvm::json::Value(nullptr));
}

void Server::onRename(const RenameParams &params,
                      lsp::Callback<lsp::WorkspaceEdit> reply) {
  auto reject = [&](StringRef why) {
    reply(llvm::make_error<lsp::LSPError>(why.str(),
                                          lsp::ErrorCode::RequestFailed));
  };
  auto found = documents.find(params.textDocument.uri.file());
  if (found == documents.end())
    return reject("Open the document before renaming a symbol.");
  const auto &doc = found->second;
  auto offset = nameOffset(doc, params.position);
  auto *local = offset ? doc.locals.at(*offset) : nullptr;

  StringRef name = params.newName;
  if (name.empty() || llvm::isDigit(name.front()) ||
      !llvm::all_of(name, isNameChar))
    return reject("Use an identifier beginning with a letter or underscore.");
  for (StringRef word :
       {"let",   "var",  "for",     "in",    "if",       "else",    "true",
        "false", "as",   "mut",     "spawn", "loop",     "until",   "return",
        "none",  "with", "without", "break", "continue", "optional"})
    if (name == word)
      return reject("This word is reserved in a local expression.");
  if (!local) {
    if (offset) {
      if (!workspace.prepare(params.textDocument.uri))
        return again<&Server::onRename>(params, std::move(reply));
      if (auto target = workspace.select(*offset)) {
        lsp::WorkspaceEdit edit;
        auto reason = workspace.rename(*target, name, edit);
        if (!reason)
          return again<&Server::onRename>(params, std::move(reply));
        if (!reason->empty())
          return reject(*reason);
        return reply(std::move(edit));
      }
    }
    return reject("Select a local, declaration or field.");
  }
  if (doc.locals.conflicts(*local, name))
    return reject("This name could change which binding a reference uses.");

  lsp::WorkspaceEdit edit;
  auto &changes = edit.changes[params.textDocument.uri.uri().str()];
  for (size_t pos : local->uses)
    changes.push_back({sourceRange(doc, pos, local->name.size()), name.str()});
  // Check the proposed document without mutating the open revision.
  if (doc.latest.parsed) {
    std::string proposed = doc.text;
    for (size_t pos : llvm::reverse(local->uses))
      proposed.replace(pos, local->name.size(), name.str());
    // (Only whether it is read: lowering is for one thread, `analyzer`.)
    auto check =
        analyze(params.textDocument.uri.file(), proposed, directories, files,
                /*overlay=*/nullptr, /*preview=*/true);
    if (!check.parsed)
      return reject("The renamed program would no longer compile.");
  }
  reply(std::move(edit));
}

void Server::onDefinition(const lsp::TextDocumentPositionParams &params,
                          lsp::Callback<std::vector<lsp::Location>> reply) {
  std::vector<lsp::Location> locations;
  auto found = documents.find(params.textDocument.uri.file());
  if (found != documents.end()) {
    const auto &doc = found->second;
    if (auto pos = nameOffset(doc, params.position)) {
      if (auto *local = doc.locals.at(*pos)) {
        locations.emplace_back(
            params.textDocument.uri,
            sourceRange(doc, local->definition, local->name.size()));
        return reply(std::move(locations));
      }
      if (auto target = fieldDefinition(doc, params.textDocument.uri, *pos)) {
        locations.push_back(*target);
        return reply(std::move(locations));
      }
    }
  }
  Word word;
  if (found != documents.end())
    if (const Declaration *declaration = find(found->second, params, word))
      if (auto location =
              locationOf(declaration->place, written(*declaration).size()))
        locations.push_back(*location);
  reply(std::move(locations));
}

/// The lines of a file: of the open document, or as it is on disk.
std::vector<StringRef> Server::sourceOf(StringRef file, StringRef documentFile,
                                        const Document &document,
                                        std::string &storage) {
  if (file == documentFile)
    return linesOf(document.text);
  auto open = documents.find(file);
  if (open != documents.end())
    return linesOf(open->second.text);
  if (auto buffer = llvm::MemoryBuffer::getFile(file))
    storage = (*buffer)->getBuffer().str();
  return linesOf(storage);
}

/// Resolve a source spelling, preferring this file to unqualified imports.
static const Declaration *resolve(const Document &doc, StringRef name) {
  auto [owner, shortName] = name.split("::");
  std::string symbol = shortName.empty() ? name.str() : (owner + "." + shortName).str();
  const Declaration *imported = nullptr;
  for (const auto &decl : doc.declarations) {
    if (decl.symbol == symbol)
      return &decl;
    if (!imported && written(decl) == name)
      imported = &decl;
  }
  return imported;
}

/// Resolve the field through its owner. A field spelling alone is not a
/// top-level symbol and may occur on many unrelated components.
static const Declaration *fieldOwner(const Document &doc, size_t pos) {
  StringRef text = doc.text;
  Lexer lexer(text.drop_front(pos));
  Token field = lexer.next();
  if (field.kind != Token::Identifier)
    return {};
  StringRef before = text.take_front(pos).rtrim();
  StringRef name;
  if (before.consume_back(".")) {
    before = before.rtrim();
    // Position(entity).x and Buffer[index].x can contain nested calls.
    // The open delimiter's frame knows the receiver before the arguments.
    if (before.ends_with(")") || before.ends_with("]")) {
      completion::Context cursor(before.drop_back());
      const auto &frame = cursor.scopes.back();
      if (frame.head.empty() || (frame.opener != "(" && frame.opener != "["))
        return {};
      before = before.take_front(frame.head.end() - before.begin());
    }
    size_t start = before.size();
    while (start && isNameChar(before[start - 1]))
      --start;
    if (const auto *local = doc.locals.at(start)) {
      name = local->type;
    } else {
      // A unique or enum may have a module qualifier.
      if (before.take_front(start).ends_with("::")) {
        start -= 2;
        while (start && isNameChar(before[start - 1]))
          --start;
      }
      name = before.drop_front(start);
    }
  } else if (lexer.next().kind == Token::Colon) {
    // A component initializer: spawn { Position { x: ... } }.
    completion::Context cursor(before);
    if (cursor.last() != "{" && cursor.last() != ",")
      return {};
    name = cursor.scopes.back().head;
  }
  if (name.empty())
    return {};
  const auto *owner = resolve(doc, name);
  if (!owner || (owner->keyword != "component" && owner->keyword != "unique" &&
                 owner->keyword != "enum" && owner->keyword != "buffer"))
    return {};

  return owner;
}

std::optional<lsp::Location> Server::fieldDefinition(const Document &doc,
                                                     const lsp::URIForFile &uri,
                                                     size_t pos) {
  const auto *owner = fieldOwner(doc, pos);
  if (!owner)
    return {};
  Token field = Lexer(StringRef(doc.text).drop_front(pos)).next();
  // Keep the original source slices so even declarations split over many
  // lines retain exact byte offsets. Use the open buffer where available.
  std::string storage;
  auto lines = sourceOf(owner->place.file, uri.file(), doc, storage);
  auto place = owner->place;
  if (unsigned(place.line) >= lines.size() ||
      unsigned(place.column) >= lines[place.line].size())
    return {};
  auto first = lines[place.line].begin() + place.column;
  auto last = lines.back().end();
  if (!last || first >= last)
    return {};
  StringRef record(first, last - first);
  Lexer header(record);
  if (header.next().spelling != written(*owner) ||
      header.next().kind != Token::LBrace)
    return {};
  for (auto member : completion::members(record, owner->keyword == "enum")) {
    if (member.name != field.spelling)
      continue;
    auto target = member.name.begin();
    while (target > lines[place.line].end())
      ++place.line;
    place.column = utf16Length(
        lines[place.line].take_front(target - lines[place.line].begin()));
    if (place.file == uri.file())
      return lsp::Location(uri, rangeAt(place, member.name.size()));
    return locationOf(place, member.name.size());
  }
  return {};
}

void Server::readDocs(SourceDocs &docs, StringRef file, StringRef path,
                      const Document &doc) {
  docs.read(sourceOf(file, path, doc, docs.storage));
  // Imports were compiled from disk. Unsaved edits in another open buffer
  // may have moved its declarations, including the comments we want.
  if (file != path)
    if (auto open = documents.find(file); open != documents.end())
      for (const auto &decl : open->second.declarations)
        if (decl.place.file == file)
          docs.openLines[written(decl)] = decl.place.line;
}

void Server::onSignature(const lsp::TextDocumentPositionParams &params,
                         lsp::Callback<llvm::json::Value> reply) {
  StringRef path = params.textDocument.uri.file();
  auto found = documents.find(path);
  if (found == documents.end())
    return reply(llvm::json::Value(nullptr));
  const Document &doc = found->second;
  auto lines = linesOf(doc.text);
  if (unsigned(params.position.line) >= lines.size())
    return reply(llvm::json::Value(nullptr));
  StringRef line = beforeCursor(lines[params.position.line], params.position.character);
  completion::Context cursor(StringRef(doc.text).take_front(line.end() - doc.text.data()));
  for (const auto &scope : llvm::reverse(cursor.scopes)) {
    if (scope.opener != "(")
      continue;
    const auto *decl = resolve(doc, scope.head);
    if (!decl || (decl->kind != lsp::SymbolKind::Function &&
                  decl->kind != lsp::SymbolKind::Method &&
                  decl->kind != lsp::SymbolKind::Event))
      continue;
    SourceDocs docs;
    readDocs(docs, decl->place.file, path, doc);
    auto [comment, code] = docs.entry(*decl);
    llvm::json::Array parameters;
    for (auto param : completion::members(code))
      parameters.emplace_back(llvm::json::Object{
          {"label", (param.name + ": " + param.type).str()}});
    llvm::json::Object signature{{"label", code}, {"parameters", std::move(parameters)}};
    auto description = docs.description(*decl, comment);
    if (!description.empty())
      signature["documentation"] = markdown(std::move(description));
    return reply(llvm::json::Object{
        {"signatures", llvm::json::Array{std::move(signature)}},
        {"activeSignature", 0}, {"activeParameter", int(scope.commas)}});
  }
  reply(llvm::json::Value(nullptr));
}

void Server::onCompletion(const lsp::TextDocumentPositionParams &params,
                          lsp::Callback<llvm::json::Value> reply) {
  llvm::json::Array items;
  auto found = documents.find(params.textDocument.uri.file());
  if (found == documents.end())
    return reply(std::move(items));
  auto lines = linesOf(found->second.text);
  if (unsigned(params.position.line) >= lines.size())
    return reply(std::move(items));
  StringRef prefix = beforeCursor(lines[params.position.line], params.position.character);
  // A comment is skipped by the lexer. An unfinished literal is an error.
  Lexer lexer(prefix);
  StringRef rest = prefix;
  for (Token token = lexer.next(); token.kind != Token::Eof; token = lexer.next()) {
    if (token.kind == Token::Error && !completion::interpolation(token))
      return reply(std::move(items));
    rest = prefix.drop_front(token.spelling.end() - prefix.begin());
  }
  if (rest.contains("//"))
    return reply(std::move(items));

  StringRef before = prefix;
  while (!before.empty() && isNameChar(before.back()))
    before = before.drop_back();
  StringRef partial = prefix.drop_front(before.size());
  StringRef module;
  if (before.consume_back("::")) {
    module = before;
    while (!before.empty() && isNameChar(before.back()))
      before = before.drop_back();
    module = module.drop_front(before.size());
  }

  const Document &doc = found->second;
  StringRef path = params.textDocument.uri.file();
  llvm::StringMap<SourceDocs> sources;
  auto docsFor = [&](StringRef file) -> const SourceDocs & {
    auto [it, added] = sources.try_emplace(file);
    if (added)
      readDocs(it->second, file, path, doc);
    return it->second;
  };
  using Kind = lsp::CompletionItemKind;
  llvm::StringSet<> seen;
  auto add = [&](StringRef label, StringRef detail, Kind kind,
                 const Declaration *decl = nullptr, StringRef moduleFile = {}) {
    if (label.empty() || !label.starts_with_insensitive(partial) ||
        !seen.insert(label).second)
      return;
    llvm::json::Object item{{"label", label.str()}, {"kind", int(kind)},
                            {"detail", detail.str()}};
    if (decl) {
      auto &source = docsFor(decl->place.file);
      auto description = kind == Kind::Field || kind == Kind::EnumMember
                             ? source.field(*decl, label)
                             : source.symbol(*decl);
      if (!description.empty())
        item["documentation"] = markdown(std::move(description));
    } else if (!moduleFile.empty())
      item["documentation"] = markdown(docsFor(moduleFile).module(label));
    items.emplace_back(std::move(item));
  };
  completion::Context cursor(StringRef(doc.text).take_front(before.end() - doc.text.data()));
  const auto &scope = cursor.scopes.back();
  if (cursor.last() == "import") {
    auto dirs = moduleDirectories(path);
    llvm::append_range(dirs, directories);
    for (const auto &dir : dirs) {
      std::error_code ec;
      for (llvm::sys::fs::directory_iterator it(dir, ec), end;
           !ec && it != end; it.increment(ec)) {
        auto file = llvm::sys::path::filename(it->path());
        if (file.consume_back(".ent") && file != llvm::sys::path::stem(path) &&
            llvm::sys::fs::is_regular_file(it->path()))
          add(file, "module", Kind::Module, nullptr, it->path());
      }
    }
    return reply(std::move(items));
  }

  bool member = cursor.last() == ".";
  bool slot = scope.opener == "{" && (cursor.last() == "{" || cursor.last() == ",");
  StringRef receiverName = member ? cursor.last(1) : scope.head;
  if (member) {
    // A previous error may have stopped type collection before a
    // component lookup or a buffer subscript. Recover its receiver.
    if (receiverName == ")" || receiverName == "]") {
      int depth = 0;
      for (int i = 1; !cursor.last(i).empty(); ++i) {
        auto word = cursor.last(i);
        if (word == ")" || word == "]") ++depth;
        if ((word == "(" || word == "[") && --depth == 0) {
          receiverName = cursor.last(i + 1);
          break;
        }
      }
    }
    if (auto *local = cursor.lookup(receiverName))
      receiverName = local->type;
    const auto &types = doc.latest.types;
    const SourceTypes::Value *inferred = nullptr;
    auto receiver = types.receivers.find(cursor.last().begin() - doc.text.data());
    if (receiver != types.receivers.end())
      inferred = &receiver->second;
    if (auto *local = cursor.lookup(cursor.last(1))) {
      auto entry = types.bindings.find(local->name.begin() - doc.text.data());
      if (entry != types.bindings.end())
        inferred = &entry->second;
    }
    if (inferred && !inferred->fields.empty()) {
      auto *owner = resolve(doc, receiverName);
      for (auto &[field, type] : inferred->fields)
        add(field, type, Kind::Field, owner);
      return reply(std::move(items));
    }
  }
  if (member || slot) {
    const Declaration *type = resolve(doc, receiverName);
    if (type && (type->keyword == "component" || type->keyword == "unique" ||
                 type->keyword == "enum" || type->keyword == "buffer")) {
      auto code = docsFor(type->place.file).entry(*type).second;
      bool cases = type->keyword == "enum";
      for (auto field : completion::members(code, cases)) {
        if (!member && llvm::is_contained(scope.assigned, field.name))
          continue;
        add(field.name, cases ? written(*type) : field.type,
            cases ? Kind::EnumMember : Kind::Field, type);
      }
      return reply(std::move(items));
    }
    if (member)
      return reply(std::move(items));
  }

  bool components = cursor.queryType() || (scope.head == "spawn" && scope.opener == "{");
  bool schedule = scope.head == "schedule" && scope.opener == "{";
  if (!components && !schedule && module.empty())
    for (auto &frame : llvm::reverse(cursor.scopes))
      for (auto &local : llvm::reverse(frame.names)) {
        StringRef type = local.type;
        auto known = doc.latest.types.bindings.find(local.name.begin() - doc.text.data());
        if (known != doc.latest.types.bindings.end()) {
          if (known->second.visibleFrom > size_t(before.end() - doc.text.data()))
            continue;
          type = known->second.type;
        }
        add(local.name, type.empty() ? StringRef("local") : type, Kind::Variable);
      }
  for (const Declaration &decl : found->second.declarations) {
    if (components && decl.keyword != "component" && decl.keyword != "tag")
      continue;
    if (scope.head == "spawn" && llvm::is_contained(scope.assigned, written(decl)))
      continue;
    if (schedule && decl.keyword != "system" && decl.keyword != "extern system" &&
        decl.keyword != "schedule")
      continue;
    StringRef symbol = decl.symbol;
    StringRef owner = symbol.contains('.') ? symbol.split('.').first : StringRef();
    if (!module.empty() && module != owner)
      continue;
    if (!components && !schedule && module.empty() && !owner.empty())
      add(owner, "module", Kind::Module, nullptr, decl.place.file);
    auto kind = llvm::StringSwitch<Kind>(decl.keyword)
                    .Cases({"system", "schedule", "fn", "proc", "extern system",
                            "extern fn", "extern proc"}, Kind::Function)
                    .Case("enum", Kind::Enum)
                    .Default(Kind::Struct);
    add(written(decl), (decl.keyword + " " + symbol).str(), kind, &decl);
  }
  if (!components && !schedule && module.empty() && cursor.scopes.size() == 1) {
    add("test", "keyword", Kind::Keyword);
    add("property", "keyword", Kind::Keyword);
    add("generator", "keyword", Kind::Keyword);
  }
  if (!components && !schedule && module.empty() &&
      llvm::any_of(cursor.scopes, [](const auto &frame) {
        return frame.head == "test" || frame.head == "property";
      })) {
    if (llvm::any_of(cursor.scopes, [](const auto &frame) {
          return frame.head == "given";
        }) && llvm::any_of(cursor.scopes, [](const auto &frame) {
          return frame.head == "property";
        }))
      add("any", "any(type, min, max)", Kind::Function);
    add("assert", "keyword", Kind::Keyword);
    if (before.rtrim().ends_with("assert"))
      add("near", "near(actual, expected, tolerance)", Kind::Function);
    for (StringRef word : {"given", "when", "then", "run"})
      add(word, "keyword", Kind::Keyword);
  }
  if (!components && !schedule && module.empty())
    for (StringRef word : {"import", "component", "tag", "unique", "enum",
                           "relation", "archetype", "capacity", "default_capacity",
                           "system", "schedule", "world", "main", "fn", "extern",
                           "spawn", "for", "mut", "with", "if", "else", "let",
                           "loop", "until", "return", "true", "false", "var",
                           "proc", "prefab", "without", "where", "buffer", "table",
                           "index", "none", "break", "continue"})
      add(word, "keyword", Kind::Keyword);
  reply(std::move(items));
}

/// Apply the same formatting as ent fmt with the editor's indentation settings.
void Server::onFormatting(const FormatParams &params,
                          lsp::Callback<std::vector<lsp::TextEdit>> reply) {
  std::vector<lsp::TextEdit> edits;
  auto found = documents.find(params.textDocument.uri.file());
  if (found == documents.end())
    return reply(std::move(edits));
  const Document &doc = found->second;
  std::string formatted;
  if (!ent::format::source(doc.text, formatted, params.width, params.fill) ||
      formatted == doc.text)
    return reply(std::move(edits));

  // Keep unchanged lines out of edits, including lines between two fixes.
  auto old = linesOf(doc.text);
  auto lines = linesOf(formatted);
  for (size_t row = 0; row + 1 < lines.size(); ++row) {
    StringRef before = old[row], after = lines[row];
    size_t start = 0;
    while (start < before.size() && start < after.size() &&
           before[start] == after[start])
      ++start;
    before = before.drop_front(start);
    after = after.drop_front(start);
    while (!before.empty() && !after.empty() && before.back() == after.back()) {
      before = before.drop_back();
      after = after.drop_back();
    }
    std::string replacement = after.str();
    if (row + 1 == old.size()) {
      // Append the missing final newline in the same edit, even if the
      // last change on this line was earlier than its last character.
      before = old[row].drop_front(start);
      replacement = lines[row].drop_front(start).str();
      replacement += StringRef(formatted).ends_with("\r\n") ? "\r\n" : "\n";
    }
    if (!before.empty() || !replacement.empty())
      edits.push_back({sourceRange(doc, doc.starts[row] + start, before.size()),
                       std::move(replacement)});
  }
  size_t end = lines.size() - 1;
  if (end < old.size() && doc.starts[end] != doc.text.size()) {
    auto last = sourceRange(doc, doc.text.size(), 0).start;
    edits.push_back({lsp::Range({int(end), 0}, last), ""});
  }
  reply(std::move(edits));
}

/// Expression anchors are the tokens the parser uses for each operation:
/// an operator, a function name, a literal, or a field after a dot.
static std::optional<lsp::Hover> expressionHover(const Document &doc,
                                                 lsp::Position pos) {
  if (unsigned(pos.line) >= doc.starts.size() || pos.character < 0)
    return {};
  size_t start = doc.starts[pos.line];
  StringRef line = StringRef(doc.text).drop_front(start).split('\n').first;
  size_t offset = start + beforeCursor(line, pos.character).size();
  auto &entries = doc.latest.types.expressions;
  auto it = entries.upper_bound(offset);
  if (it == entries.begin())
    return {};
  auto &[anchor, value] = *--it;
  Token token = Lexer(StringRef(doc.text).drop_front(anchor)).next();
  if (token.kind == Token::Eof || offset > anchor + token.spelling.size())
    return {};
  // String literals may span interpolations and non-ASCII text.
  size_t length = token.spelling.size();
  if (token.kind == Token::String || token.kind == Token::Char) {
    length = utf16Length(token.spelling);
  }
  lsp::Hover hover(sourceRange(doc, anchor, length));
  hover.contents.value = "```ent\n" + value.type + "\n```";
  return hover;
}

void Server::onHover(const lsp::TextDocumentPositionParams &params,
                     lsp::Callback<std::optional<lsp::Hover>> reply) {
  auto found = documents.find(params.textDocument.uri.file());
  if (found != documents.end()) {
    const auto &doc = found->second;
    if (auto pos = nameOffset(doc, params.position)) {
      if (auto *local = doc.locals.at(*pos)) {
        lsp::Hover hover(sourceRange(doc, *pos, local->name.size()));
        std::string type = local->type;
        auto inferred = doc.latest.types.bindings.find(local->definition);
        if (inferred != doc.latest.types.bindings.end() &&
            !inferred->second.fields.empty()) {
          type += " { ";
          for (auto &[field, fieldType] : inferred->second.fields)
            type += field + ": " + fieldType + ", ";
          type.resize(type.size() - 2);
          type += " }";
        }
        hover.contents.value = "```ent\n" + local->name +
                               (type.empty() ? "" : ": " + type) + "\n```";
        return reply(std::move(hover));
      }
      StringRef path = params.textDocument.uri.file();
      Token token = Lexer(StringRef(doc.text).drop_front(*pos)).next();
      if (!workspace.prepare(params.textDocument.uri))
        return again<&Server::onHover>(params, std::move(reply));
      if (auto target = workspace.select(*pos)) {
        size_t left = 0, all = 0;
        auto summary = workspace.usage(*target, nullptr, &left, &all);
        if (left)
          summary += "\n*Still reading " + std::to_string(left) + " of " +
                     std::to_string(all) +
                     " files that may use this. Hover again for the rest.*\n";
        if (!summary.empty()) {
          lsp::Hover hover(sourceRange(doc, *pos, target->name().size()));
          SourceDocs docs;
          readDocs(docs, target->file, path, doc);
          for (const auto &decl : doc.declarations) {
            if (decl.place.file != target->file || written(decl) != target->owner)
              continue;
            if (!target->member.empty())
              hover.contents.value = docs.field(decl, target->member);
            else {
              hover.contents.value = docs.symbol(decl);
              if (!decl.access.empty())
                hover.contents.value += "---\n" + decl.access + "\n";
              for (auto &wait : decl.waits)
                hover.contents.value += "\nIn a schedule, " + wait + ".\n";
            }
            break;
          }
          hover.contents.value += summary;
          return reply(std::move(hover));
        }
      }
      if (const auto *owner = fieldOwner(doc, *pos)) {
        SourceDocs docs;
        readDocs(docs, owner->place.file, path, doc);
        auto description = docs.field(*owner, token.spelling);
        if (!description.empty()) {
          lsp::Hover hover(sourceRange(doc, *pos, token.spelling.size()));
          hover.contents.value = std::move(description);
          return reply(std::move(hover));
        }
      }
      StringRef line =
          StringRef(doc.text).slice(doc.starts[params.position.line], *pos);
      if (line.trim() == "import" || token.spelling.contains("::")) {
        auto module = token.spelling.split("::").first;
        for (const auto &decl : doc.declarations) {
          StringRef symbol = decl.symbol;
          if (!symbol.contains('.') || symbol.split('.').first != module)
            continue;
          SourceDocs docs;
          readDocs(docs, decl.place.file, path, doc);
          lsp::Hover hover(sourceRange(doc, *pos, module.size()));
          hover.contents.value = docs.module(module);
          return reply(std::move(hover));
        }
      }
    }
  }
  Word word;
  const Declaration *declaration =
      found == documents.end() ? nullptr : find(found->second, params, word);
  if (!declaration) {
    if (found != documents.end())
      return reply(expressionHover(found->second, params.position));
    return reply(std::nullopt);
  }

  SourceDocs docs;
  readDocs(docs, declaration->place.file, params.textDocument.uri.file(),
           found->second);
  lsp::Hover hover(sourceRange(
      found->second, found->second.starts[params.position.line] + word.begin,
      word.end - word.begin));
  std::string &text = hover.contents.value;
  text = docs.symbol(*declaration);
  if (!declaration->access.empty())
    text += "---\n" + declaration->access + "\n";
  for (const std::string &wait : declaration->waits)
    text += "\nIn a schedule, " + wait + ".\n";
  reply(std::move(hover));
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  llvm::cl::opt<std::string> check("check", llvm::cl::desc("Check one source file"));
  llvm::cl::opt<bool> formatInput("format-stdin",
                                 llvm::cl::desc("Format ent-lang source from stdin"));
  llvm::cl::opt<bool> litTest(
      "lit-test",
      llvm::cl::desc("Read messages separated by lines of '// -----', and "
                     "write the answers indented: for tests"));
  llvm::cl::opt<lsp::Logger::Level> logLevel(
      "log", llvm::cl::desc("How much to say on standard error"),
      llvm::cl::values(
          clEnumValN(lsp::Logger::Level::Error, "error", "Errors only"),
          clEnumValN(lsp::Logger::Level::Info, "info", "What it does"),
          clEnumValN(lsp::Logger::Level::Debug, "verbose", "Everything")),
      llvm::cl::init(lsp::Logger::Level::Error));
  llvm::cl::ParseCommandLineOptions(argc, argv, "ent-lang language server\n");
  lsp::Logger::setLogLevel(logLevel);

  if (formatInput) {
    auto input = llvm::MemoryBuffer::getSTDIN();
    std::string formatted;
    if (!input || !ent::format::source((*input)->getBuffer(), formatted)) {
      llvm::errs() << "cannot safely format source, check tokens and delimiters\n";
      return 1;
    }
    llvm::outs() << formatted;
    return 0;
  }

  // The devices and the library modules that come with the compiler: next
  // to the build directory (build/bin/ent-lsp, devices/ and lib/), or where
  // ENT_DEVICES and ENT_LIB say.
  std::vector<std::string> directories;
  for (auto [variable, folder] :
       {std::pair<const char *, const char *>{"ENT_DEVICES", "devices"},
        {"ENT_LIB", "lib"}}) {
    if (const char *given = std::getenv(variable)) {
      directories.push_back(given);
      continue;
    }
    SmallString<256> path(
        llvm::sys::fs::getMainExecutable(argv[0], (void *)&main));
    llvm::sys::path::remove_filename(path);
    llvm::sys::path::append(path, "..", "..", folder);
    llvm::sys::path::remove_dots(path, /*remove_dot_dot=*/true);
    if (llvm::sys::fs::is_directory(path))
      directories.push_back(std::string(path));
  }

  if (check.getNumOccurrences())
    return checkFile(check, directories);

  // A test's files are nowhere on disk.
  if (litTest)
    lsp::URIForFile::registerSupportedScheme("test");
  llvm::sys::ChangeStdinToBinary();
  lsp::JSONTransport transport(stdin, llvm::outs(),
                               litTest ? lsp::JSONStreamStyle::Delimited
                                       : lsp::JSONStreamStyle::Standard,
                               /*PrettyOutput=*/litTest);
  lsp::MessageHandler handler(transport);
  Server server(std::move(directories));
  if (litTest)
    server.waitForIndex();
  handler.method("initialize", &server, &Server::onInitialize);
  handler.notification("initialized", &server, &Server::onInitialized);
  handler.method("shutdown", &server, &Server::onShutdown);
  handler.notification("textDocument/didOpen", &server,
                       &Server::locked<&Server::onOpen, lsp::DidOpenTextDocumentParams>);
  handler.notification("textDocument/didChange", &server,
                       &Server::locked<&Server::onChange, lsp::DidChangeTextDocumentParams>);
  handler.notification("textDocument/didClose", &server,
                       &Server::locked<&Server::onClose, lsp::DidCloseTextDocumentParams>);
  handler.method("textDocument/inlayHint", &server,
                 &Server::whenSettled<&Server::onHints, HintParams, llvm::json::Value>);
  handler.method("textDocument/semanticTokens/full", &server,
                 &Server::whenSettled<&Server::onTokens, lsp::DocumentSymbolParams, llvm::json::Value>);
  handler.method("textDocument/documentSymbol", &server,
                 &Server::whenSettled<&Server::onSymbols, lsp::DocumentSymbolParams,
                            std::vector<lsp::DocumentSymbol>>);
  handler.method("textDocument/implementation", &server,
                 &Server::whenSettled<&Server::onImplementation, lsp::TextDocumentPositionParams,
                            std::vector<lsp::Location>>);
  handler.method("textDocument/references", &server,
                 &Server::whenSettled<&Server::onReferences, ReferenceParams,
                            std::vector<lsp::Location>>);
  handler.method("workspace/symbol", &server,
                 &Server::answer<&Server::onWorkspaceSymbols, SymbolQuery,
                       llvm::json::Value>);
  handler.method("textDocument/prepareRename", &server,
                 &Server::whenSettled<&Server::onPrepareRename, lsp::TextDocumentPositionParams,
                            llvm::json::Value>);
  handler.method("textDocument/codeAction", &server,
                 &Server::whenSettled<&Server::onCodeAction, lsp::CodeActionParams,
                            std::vector<lsp::CodeAction>>);
  handler.method("textDocument/rename", &server,
                 &Server::whenSettled<&Server::onRename, RenameParams,
                            lsp::WorkspaceEdit>);
  handler.method("textDocument/definition", &server,
                 &Server::whenSettled<&Server::onDefinition, lsp::TextDocumentPositionParams,
                            std::vector<lsp::Location>>);
  handler.method("textDocument/signatureHelp", &server,
                 &Server::answerSoon<&Server::onSignature, lsp::TextDocumentPositionParams,
                           llvm::json::Value>);
  handler.method("textDocument/completion", &server,
                 &Server::answerSoon<&Server::onCompletion, lsp::TextDocumentPositionParams,
                           llvm::json::Value>);
  handler.method("textDocument/formatting", &server,
                 &Server::answer<&Server::onFormatting, FormatParams,
                       std::vector<lsp::TextEdit>>);
  handler.method("textDocument/hover", &server,
                 &Server::whenSettled<&Server::onHover, lsp::TextDocumentPositionParams,
                            std::optional<lsp::Hover>>);
  server.coverage.publish = handler.outgoingNotification<lsp::PublishDiagnosticsParams>(
      "textDocument/publishDiagnostics");

  if (llvm::Error error = transport.run(handler)) {
    lsp::Logger::error("transport error: {0}", error);
    llvm::consumeError(std::move(error));
    return 1;
  }
  return server.shutdownRequested ? 0 : 1;
}
