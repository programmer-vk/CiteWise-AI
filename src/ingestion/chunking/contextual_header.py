def section_label(doc_title: str, section_path: tuple[str, ...]) -> str:
    """'A > B' from a heading path, without repeating the document title."""
    path = list(section_path)
    if path and path[0].casefold() == doc_title.casefold():
        path = path[1:]
    return " > ".join(path)


def build_context_header(category: str, doc_title: str, section: str) -> str:
    """Short prefix that makes a chunk understandable on its own, e.g. '[banking] About ZX Bank Ltd. > Services Offered'."""
    header = f"[{category}] {doc_title}"
    return f"{header} > {section}" if section else header
