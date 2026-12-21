"""One-to-one NBSP source-span location; acceptance remains a strict caller check."""
def locate_span(quote, source):
    if not isinstance(quote, str) or not quote.strip() or not isinstance(source, str):
        return {"kind": "unmatched"}
    start = source.find(quote)
    if start >= 0:
        return dict(kind="verbatim", start=start, end=start + len(quote),
                    original_excerpt=source[start:start + len(quote)])
    # One-to-one codepoint replacement: offsets still address the ORIGINAL.
    candidate = quote.replace("\u00a0", "\u0020")
    comparison = source.replace("\u00a0", "\u0020")
    start = comparison.find(candidate)
    if start < 0:
        return {"kind": "unmatched"}
    if comparison.find(candidate, start + 1) >= 0:
        return {"kind": "ambiguous"}
    original = source[start:start + len(quote)]
    differences = [
        dict(index=i, source_codepoint=f"U+{ord(a):04X}", model_codepoint=f"U+{ord(b):04X}")
        for i, (a, b) in enumerate(zip(original, quote)) if a != b
    ]
    if not differences or any(
        {d["source_codepoint"], d["model_codepoint"]} != {"U+00A0", "U+0020"}
        for d in differences
    ):
        return {"kind": "unmatched"}
    return dict(kind="exact_restoration_candidate", start=start, end=start + len(quote),
                original_excerpt=original, differences=differences,
                production_accepted=False, model_quote_rewritten=False)

