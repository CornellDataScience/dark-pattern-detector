"""Build localization candidates from the layout of a single UI parse."""

from statistics import median


PROPOSAL_RECIPE = {
    "version": 1, "padding_line_heights": 0.35, "max_row_height": 0.15,
    "inline_gap_line_heights": 2,
}


def _aligned_rows(anchors, aspect, platform):
    # Large panels can cross several text lines. Keep them for the XY cuts.
    short = [r for r in anchors if r["box"][3] - r["box"][1] <= PROPOSAL_RECIPE["max_row_height"]]
    lines = []
    for r in sorted(short, key=lambda r: r["box"][1] + r["box"][3]):
        _, y1, _, y2 = r["box"]
        if lines:
            _, top, _, bottom = lines[-1][0]["box"]
            if abs((y1 + y2) - (top + bottom)) <= min(y2 - y1, bottom - top):
                lines[-1].append(r)
                continue
        lines.append([r])
    for line in lines:
        line.sort(key=lambda r: r["box"][0])
        if platform == "mobile" and len(line) > 1:
            yield line  # A settings label and its switch may be on opposite sides.
        run = []
        right = 0.
        for r in line:
            x1, y1, x2, y2 = r["box"]
            if run and x1 - right > PROPOSAL_RECIPE["inline_gap_line_heights"] * (y2 - y1) * aspect:
                if len(run) > 1:
                    yield run
                run = []
            right = max(right, x2) if run else x2
            run.append(r)
        if len(run) > 1:
            yield run


def _whitespace_groups(anchors, size):
    """Split at the widest empty horizontal or vertical strip in original pixels."""
    pending = [anchors]
    while pending:
        members = pending.pop()
        if len(members) < 2:
            continue
        yield members
        gap, cut = 0., None
        for axis, scale in enumerate(size):
            ordered = sorted(members, key=lambda r: r["box"][axis])
            end = ordered[0]["box"][axis + 2]
            for index, r in enumerate(ordered[1:], 1):
                distance = (r["box"][axis] - end) * scale
                if distance > gap:
                    gap, cut = distance, (ordered, index)
                end = max(end, r["box"][axis + 2])
        if cut:
            ordered, index = cut
            pending.extend((ordered[index:], ordered[:index]))


def layout_proposals(regions, size, platform):
    """Propose distinct, clipped boxes with links to the original parser entries."""
    # Merged elements already contain the OCR assigned to them.
    anchors = [r for r in regions if r["parser_id"].startswith("elements:")] or regions
    aspect = size[1] / size[0]
    seen = {tuple(r["box"]) for r in regions}
    proposals = []
    for kind, groups in (("padded", ([r] for r in regions if r["text_source"] == "ocr")),
                         ("row", _aligned_rows(anchors, aspect, platform)),
                         ("group", _whitespace_groups(anchors, size))):
        for members in groups:
            boxes = [r["box"] for r in members]
            margin = PROPOSAL_RECIPE["padding_line_heights"] * median(b[3] - b[1] for b in boxes)
            box = (max(0., min(b[0] for b in boxes) - margin * aspect),
                   max(0., min(b[1] for b in boxes) - margin),
                   min(1., max(b[2] for b in boxes) + margin * aspect),
                   min(1., max(b[3] for b in boxes) + margin))
            if box in seen:
                continue
            seen.add(box)
            readable = [r for r in members if r["text"].strip()]
            text_members = [r for r in readable if r["text_source"] == "ocr"] or readable or members[:1]
            if kind == "group":
                text_members = sorted(text_members, key=lambda r: (r["box"][1], r["box"][0]))
            proposals.append({
                "parser_id": f"{kind}:{len(proposals)}", "box": list(box),
                "text": " ".join(r["text"].strip() for r in text_members),
                "text_source": text_members[0]["text_source"],
                "member_ids": [r["parser_id"] for r in members],
                "icon_captions": " ".join(r["text"] for r in readable if r["text_source"] == "generated_caption"),
            })
    return proposals
