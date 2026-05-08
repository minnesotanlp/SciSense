# Comprehensive lists of file extensions for code and documentation files
CODE_FILE_SIZE = 100 * 1024  # 100 MB
DOC_FILE_SIZE = 1 * 1024 * 1024  # 10 MB
CODE_EXTS = {
    # C family
    ".c", ".h",
    ".cpp", ".cc", ".cxx", ".c++", ".hpp", ".hh", ".hxx", ".h++",
    ".m",       # Objective‑C / MATLAB
    ".mm",
    ".cs",
    ".d",

    # Java ecosystem
    ".java", ".class", ".jar",
    ".kt", ".kts",
    ".scala", ".sc",
    ".groovy", ".gvy", ".gy", ".gsh",

    # JavaScript / TypeScript
    ".js", ".mjs", ".cjs", ".jsx",
    ".ts", ".tsx",

    # Web markup / styling
    ".html", ".htm", ".xhtml",
    ".css", ".scss", ".sass", ".less",
    ".xml", ".json",

    # Scripting languages
    ".py", ".pyw",
    ".rb", ".erb",
    ".pl", ".pm", ".t",
    ".php", ".php3", ".php4", ".php5", ".php6", ".phtml",
    ".lua",
    ".r", ".R",
    ".jl",
    ".sh", ".bash", ".zsh",
    ".ps1", ".psm1", ".psd1",
    ".bat", ".cmd",
    ".tcl",

    # Functional languages
    ".hs", ".lhs",
    ".erl", ".hrl",
    ".ex", ".exs",
    ".ml", ".mli",
    ".fs", ".fsi", ".fsx",
    ".lisp", ".lsp", ".cl", ".scm", ".ss", ".cljs",

    # Systems & DSLs
    ".go",
    ".rs",
    ".swift",
    ".dart",
    ".vhd", ".vhdl", ".vh",
    ".sv", ".svh",
    ".s", ".asm",
    ".f", ".for", ".f90", ".f95", ".f03", ".f08",
    ".pas", ".pp", ".dfm",
    ".adb", ".ads",
    ".cob", ".cbl",

    # Build / config scripts
    ".cmake", ".gradle",
    ".yaml", ".yml",
    ".ini",
    ".toml",

    # Templates & view languages
    ".hbs", ".mustache",
    ".ejs",
    ".pug", ".jade",
    ".twig",

    # Special filenames (no extension)
    "Makefile",
    "Dockerfile",
    "CMakeLists.txt",
}

DOC_EXTS = {
    # Markdown & lightweight markup
    ".md", ".markdown", ".mdown", ".mkdn", ".mkd", ".mdwn", ".mdtxt", ".mdtext",
    ".rst",
    ".adoc", ".asciidoc",
    ".textile",
    ".org",
    ".wiki",

    # Plain text & simple formats
    ".txt",
    ".rtf",
    ".yaml", ".yml",
    ".toml",
    ".ini",

    # Structured markup & XML-based
    ".xml",      # DocBook, general XML docs
    ".dbk",      # DocBook
    ".dita", ".ditamap",
    ".tex", ".ltx",
    ".html", ".htm", ".xhtml",

    # Office & rich-text documents
    ".doc", ".docx",
    ".odt",
    ".pdf",
    ".xls", ".xlsx",
    ".ppt", ".pptx",
    ".epub",
    ".chm",

    # Manpages & help formats
    ".man",
    ".1", ".2", ".3", ".4", ".5", ".6", ".7", ".8", ".9",
    ".roff", ".ms", ".me",
    ".info",

    # Translation / localization
    ".po", ".mo",
    ".xliff", ".xlf",
}


ALLOWED_EXTS = {
    **{ext: CODE_FILE_SIZE for ext in CODE_EXTS},
    **{ext: DOC_FILE_SIZE for ext in DOC_EXTS},
}

if __name__ == '__main__':
    print(f"{ALLOWED_EXTS}")
