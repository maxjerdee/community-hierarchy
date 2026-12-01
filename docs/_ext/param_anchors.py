"""Lay out function arguments the way ``Config`` attributes are laid out.

Sphinx renders a function's "Parameters" section as one bulleted list, with no
link target per argument.  This extension replaces that list with one entry per
argument, matching the attribute entries of ``Config``: the argument's name
with a permalink, its description, then its type.  Each entry is registered in
the Python domain as ``<function>.<argument>``, so prose links to it exactly as
it links to a ``Config`` attribute::

    {attr}`num_samples <community_hierarchy.fit.num_samples>`
"""
from __future__ import annotations

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx


def _field_argument(field: nodes.field, kind: str) -> str | None:
    """The argument named by a raw ``:param x:`` or ``:type x:`` field, else None."""
    words = field[0].astext().split()
    if len(words) >= 2 and words[0] == kind:
        return words[-1]  # ":param int x:" also names x last
    return None


def lay_out_arguments(app: Sphinx, domain: str, objtype: str, content: nodes.Element) -> None:
    if domain != "py" or objtype not in {"function", "method"}:
        return
    signature = content.parent[0]
    module = signature.get("module") or ""
    fullname = ".".join(part for part in (module, signature.get("fullname") or "") if part)
    if not fullname:
        return
    py = app.env.get_domain("py")

    for field_list in [child for child in content.children if isinstance(child, nodes.field_list)]:
        descriptions: dict[str, nodes.field] = {}
        types: dict[str, nodes.field] = {}
        for field in list(field_list.children):
            if (name := _field_argument(field, "param")) is not None:
                descriptions[name] = field
            elif (name := _field_argument(field, "type")) is not None:
                types.setdefault(name, field)
            else:
                continue
            field_list.remove(field)
        for name in set(types) - set(descriptions):  # a type with no description stays a field
            field_list += types.pop(name)

        entries = []
        for name, field in descriptions.items():
            target = f"{fullname}.{name}"
            entry = addnodes.desc(domain="py", objtype="attribute", desctype="attribute",
                                  classes=["py", "attribute"], no_index=False)
            sig = addnodes.desc_signature("", "", ids=[target], module=module,
                                          fullname=target[len(module) + 1:] if module else target,
                                          classes=["sig", "sig-object"])
            sig += addnodes.desc_name(name, name)
            entry += sig
            body = addnodes.desc_content()
            body += field[1].children
            if name in types:
                type_field = nodes.field("", nodes.field_name("", "Type"),
                                         nodes.field_body("", *types[name][1].children))
                body += nodes.field_list("", type_field)
            entry += body
            entries.append(entry)
            py.note_object(target, "attribute", target, location=sig)

        position = content.index(field_list)
        if not field_list.children:
            content.remove(field_list)
        for offset, entry in enumerate(entries):
            content.insert(position + offset, entry)


def setup(app: Sphinx) -> dict[str, object]:
    # after autodoc and the type-hint extensions have written their fields
    app.connect("object-description-transform", lay_out_arguments, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
