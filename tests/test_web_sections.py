from sophon_harness.web_sections import _section_text


def test_fragment_selects_documentation_after_large_page_intro():
    html = "<main>" + "<p>Introduction</p>" * 1000 + """
    <section id="operations"><h2>Operations</h2>
    <dl><dt id="library.open">Open a record</dt>
    <dd><p>Use the record identifier.</p><script>ignore this</script></dd></dl></section>
    <section id="other">Unrelated material.</section></main>
    """
    assert _section_text(html, "library.open") == "Open a record Use the record identifier."
    assert _section_text(html, "operations") == "Operations Open a record Use the record identifier."
    assert _section_text(html, "absent") == ""
