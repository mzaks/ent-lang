add_mlir_library(MLIREntImport
  Lexer.cpp
  Parser.cpp
  Scan.cpp

  LINK_LIBS PUBLIC
  MLIREnt
  MLIRArithDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRIR
)
