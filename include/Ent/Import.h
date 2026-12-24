#ifndef ENT_IMPORT_H
#define ENT_IMPORT_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <functional>
#include <map>
#include <optional>

namespace llvm {
class SourceMgr;
} // namespace llvm

namespace mlir::ent {

/// The files a program is made of, as the importer found them: its
/// source and those of the modules it imports (the program's first, each
/// module where it is first imported), and the files it declares that it
/// needs when it runs (`asset`), each by the name the program knows it by
/// and where it is.
struct ImportedFiles {
  std::vector<std::string> sources;
  /// Test names in dispatch order, if the root is a test file.
  struct Test {
    std::string name, literal;
    unsigned line, column;
    bool property;
  };
  std::vector<Test> tests;
  /// Source locations and binding names for generator draws in this file.
  std::vector<std::string> generators;
  std::vector<std::pair<std::string, std::string>> assets;
};

/// Asked for a module that is neither next to the file that imports it nor
/// in an `-I` directory: its name, that file and its text, and all the
/// directories modules are looked for in. Gives the path of the module's
/// file, or nothing: then it is looked for in those that are left.
using ModuleFinder =
    std::function<std::string(StringRef name, StringRef importer,
                              StringRef text, ArrayRef<std::string> searched)>;

/// Where the modules `importer` imports are looked for first, in order:
/// next to it, then in the directories the `-I` option names.
SmallVector<std::string> moduleDirectories(StringRef importer);

/// What the words of a source say it declares and imports, whether or not
/// it parses.
struct SourceScan {
  struct Word {
    /// What it is declared with (`component`, `extern fn`); empty for an
    /// import.
    std::string keyword;
    std::string name;
    /// Where the name stands, counted from 0.
    int line = 0, column = 0;
  };
  std::vector<Word> declarations, imports;
};
SourceScan scanEnt(StringRef text);

/// Optional editor data, indexed by byte offset in the main source buffer.
/// Own the spellings so they outlive the MLIR context, including when a
/// later parse error prevents construction of a complete module.
struct SourceTypes {
  /// In-memory module revisions for editor analysis and rename previews.
  std::function<std::optional<StringRef>(StringRef)> overlay;
  struct Value {
    std::string type;
    std::vector<std::pair<std::string, std::string>> fields;
    size_t visibleFrom = 0; // after a local's initializer
  };
  std::map<size_t, Value> bindings, expressions, receivers;
  /// Fields available at an unresolved member access, keyed by field offset.
  std::map<size_t, Value> unknownFields;
  std::map<size_t, std::string> requiredFields;

  /// Main-buffer boundaries recorded while unwinding a failed parse.
  size_t failedStatement = llvm::StringRef::npos;
  size_t failedDeclaration = llvm::StringRef::npos;
  /// Modules a diagnostic retry reads for the ones the main source names
  /// and nobody finds (a misspelled import).
  std::map<std::string, std::string> standIns;
  /// A diagnostic retry must never verify or lower its incomplete program.
  bool diagnosticsOnly = false;
};

/// Parse ent-lang source (a `.ent` file, the main buffer of `sourceMgr`)
/// into a module of the `ent` dialect, with locations pointing into the
/// source. Reports errors through the context's diagnostics and returns
/// null if there are any. Imported modules are looked for next to the
/// importing file, then in the directories the `-I` option names, then by
/// `find`, if there is one, then in `directories` (as `tools/ent` has them:
/// those of the compiler last). With `files`, what the program is made of
/// is written there. `moduleCapacity`, if not 0, is the `default_capacity`
/// of a source without `main` that says none: how many there may be is for
/// the program that imports it to say (an editor shows it by itself).
OwningOpRef<ModuleOp> importEnt(llvm::SourceMgr &sourceMgr,
                                MLIRContext *context,
                                ArrayRef<std::string> directories = {},
                                ImportedFiles *files = nullptr,
                                ModuleFinder find = {},
                                int64_t moduleCapacity = 0,
                                SourceTypes *types = nullptr);

} // namespace mlir::ent

#endif // ENT_IMPORT_H
