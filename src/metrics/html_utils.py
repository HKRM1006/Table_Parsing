"""HTML normalization for TEDS evaluation (pure, decoupled from reconstruction)."""

from lxml import etree, html


def normalize_for_teds(markup: str) -> etree._Element:
    root = html.fragment_fromstring(markup, create_parent="div")
    tables = root.xpath(".//table")
    if not tables:
        raise ValueError("Expected HTML containing a table")
    table = tables[0]
    for group in table.xpath(".//thead | .//tbody | .//tfoot"):
        group.drop_tag()
    for node in list(table.iter()):
        if node.tag == "th":
            node.tag = "td"
        if node.tag == "td":
            text = " ".join(node.text_content().split())
            for child in list(node):
                node.remove(child)
            node.text = text
        attrs = {
            key: str(int(node.attrib[key]))
            for key in ("colspan", "rowspan")
            if key in node.attrib and int(node.attrib[key]) > 1 and node.tag == "td"
        }
        node.attrib.clear()
        node.attrib.update(attrs)
    row = None
    for node in list(table):
        if node.tag != "td":
            row = None
            continue
        if row is None:
            row = etree.Element("tr")
            table.insert(table.index(node), row)
        row.append(node)
    return table
