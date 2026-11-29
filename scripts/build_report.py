"""Build the paper from the text and the saved experiment outputs."""

from pathlib import Path
import json
import csv
import hashlib
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report'
WORK = ROOT / '.qa' / 'paper'
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

# Standard fonts keep the report easy to rebuild on another machine.
FONT, BOLD, ITALIC = 'Times-Roman', 'Times-Bold', 'Times-Italic'
INK = colors.HexColor('#17374b')
styles = {
    'body': ParagraphStyle('body', fontName=FONT, fontSize=11, leading=13.4, spaceAfter=8.0),
    'title': ParagraphStyle('title', fontName=BOLD, fontSize=28, leading=31, textColor=INK, spaceAfter=7),
    'section': ParagraphStyle('section', fontName=BOLD, fontSize=16, leading=19, textColor=INK, spaceAfter=7),
    'sub': ParagraphStyle('sub', fontName=ITALIC, fontSize=12, leading=15, spaceAfter=12),
    'caption': ParagraphStyle('caption', fontName=FONT, fontSize=9.2, leading=11, spaceAfter=10),
    'small': ParagraphStyle('small', fontName=FONT, fontSize=9, leading=11, spaceAfter=4),
    'eq': ParagraphStyle('eq', fontName='Courier', fontSize=8.8, leading=12, leftIndent=8, spaceAfter=5),
    'ref': ParagraphStyle('ref', fontName=FONT, fontSize=10.2, leading=13, spaceAfter=12),
}


def read_json(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def read_csv(name):
    with (ROOT / 'results' / name).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def para(text, style='body'):
    return Paragraph(escape(str(text)), styles[style])


def table(headers, rows, widths=None):
    data = [[para(x, 'small') for x in headers]] + [[para(x, 'small') for x in row] for row in rows]
    result = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
    result.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eaf0f3')),
        ('LINEBELOW', (0, 0), (-1, 0), .6, INK),
        ('LINEBELOW', (0, -1), (-1, -1), .4, colors.HexColor('#a9b7c0')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    return result


def named_table(name):
    if name == 'dataset':
        d = read_json('diagnostics/diagnostics.json')['data']
        return table(['Data check', 'Count'], [
            ['Ratings', f"{d['ratings']:,}"], ['Users', f"{d['users']:,}"],
            ['Movies with ratings', f"{d['rated_movies']:,}"],
            ['Movie metadata rows', f"{d['metadata_movies']:,}"],
            ['Background catalog', f"{d['training_catalog_movies']:,}"],
        ], [330, 162])
    if name == 'cohort':
        a, b = read_json('validation_cohort.json'), read_json('test_cohort.json')
        rows = [[label, a[key], b[key]] for label, key in [
            ('Assigned users', 'assigned_users'), ('Fewer than 30 catalog ratings', 'too_few_ratings'),
            ('No held-out positive', 'no_heldout_positive'), ('Evaluated users', 'evaluated_users')]]
        return table(['Cohort step', 'Validation', 'Test'], rows, [292, 100, 100])
    if name == 'selected':
        f = read_json('frozen_choices.json')['selected']
        rows = []
        for budget in [5, 10, 20]:
            for method in ['factorization', 'hybrid']:
                r = f[str(budget)][method]
                model = r['model'].replace('factors_', '').replace('_regularization_', ' / ')
                rows.append([budget, method, model, '-' if r['weight'] is None else r['weight'],
                             f"{r['validation_ndcg10']:.5f}"])
        return table(['Ratings', 'Method', 'Factors / lambda', 'CF weight', 'Val. NDCG'], rows,
                     [48, 104, 130, 85, 125])
    if name == 'main':
        rows = [[r['budget'], r['method'], f"{float(r['ndcg10']):.5f}",
                 f"{float(r['recall10']):.5f}", f"{100*float(r['coverage']):.2f}%"]
                for r in read_csv('test_summary.csv')]
        return table(['Ratings', 'Method', 'NDCG@10', 'Recall@10', 'Coverage'], rows, [48, 114, 110, 110, 110])
    if name == 'comparisons':
        d = read_json('hypothesis_comparisons.json')
        m = read_json('matched_backbone_comparison.json')
        records = [('H1: hybrid - CF, 5 ratings', d['hybrid_minus_factorization_at_5']),
                   ('H2: CF - popularity, 20', d['factorization_minus_popularity_at_20']),
                   ('Matched: hybrid - same CF, 5', m['hybrid_minus_same_backbone_at_5'])]
        return table(['Comparison', 'Mean difference', '95% paired interval'],
                     [[label, f"{r['mean_difference']:.5f}", f"[{r['ci95_low']:.5f}, {r['ci95_high']:.5f}]"]
                      for label, r in records], [222, 112, 158])
    if name == 'matched':
        return table(['Ratings', 'Method, same factor model', 'NDCG@10', 'Coverage'],
                     [[r['budget'], r['method'], f"{float(r['ndcg10']):.5f}",
                       f"{100*float(r['coverage']):.2f}%"] for r in read_csv('matched_backbone_summary.csv')],
                     [50, 220, 112, 110])
    raise KeyError(name)


def header(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(INK)
    canvas.setFont(FONT, 9)
    canvas.drawString(60, 760, 'After the credits | MAT 422')
    canvas.drawRightString(552, 760, 'Aashir Javed')
    canvas.setFillColor(colors.HexColor('#59656c'))
    canvas.drawString(60, 31, 'Final paper | November 22, 2026')
    canvas.drawRightString(552, 31, str(doc.page))
    canvas.restoreState()


def main():
    pages = json.loads((OUT / 'sections.json').read_text(encoding='utf-8'))
    pages += json.loads((OUT / 'results_sections.json').read_text(encoding='utf-8'))
    story = []
    for index, page in enumerate(pages):
        if index:
            story.append(PageBreak())
        if index == 0:
            story.extend([para('After the credits', 'title'),
                          para('Personalized recommendations with limited rating history', 'sub'),
                          para('Aashir Javed | MAT 422 | Final project', 'caption'), Spacer(1, 8)])
        story.extend([para(page['title'], 'section'), para(page.get('subtitle', ''), 'sub')])
        for text in page.get('paragraphs', []):
            story.append(para(text))
        for equation in page.get('equations', []):
            story.append(para(equation, 'eq'))
        if 'table' in page:
            captions = {
                'dataset': 'Table 1. Executed dataset and catalog checks.',
                'cohort': 'Table 2. Assigned users and eligibility exclusions.',
                'selected': 'Table 3. Settings chosen using validation NDCG@10.',
                'main': 'Table 4. Final test metrics over the same 793 users.',
                'comparisons': 'Table 5. Paired NDCG differences and unadjusted bootstrap intervals.',
                'matched': 'Table 6. Selected hybrid versus its fixed collaborative model.',
            }
            story.extend([Spacer(1, 4), named_table(page['table']), Spacer(1, 5),
                          para(captions[page['table']], 'caption')])
        for figure in page.get('figures', []):
            image = Image(str(ROOT / figure['path']))
            width = figure.get('width', 492)
            image.drawHeight = image.imageHeight * width / image.imageWidth
            image.drawWidth = width
            story.extend([image, para(figure['caption'], 'caption')])
        for reference in page.get('references', []):
            label = escape(reference['text'])
            links = ' | '.join(f'<link href="{escape(url)}" color="#164f79">{escape(name)}</link>'
                               for name, url in reference['links'].items())
            story.append(Paragraph(label + '<br/>' + links, styles['ref']))
        for text in page.get('after', []):
            story.append(para(text))
        if 'end_heading' in page:
            story.extend([Spacer(1, 8), para(page['end_heading'], 'section')])
            story.append(para(page['end_paragraph']))
        for phase in page.get('phases', []):
            story.extend([para(phase['heading'], 'sub'),
                          para('prompt: ' + phase['prompt']),
                          para('follow-up: ' + phase['follow_up']),
                          para(phase['discussion']), Spacer(1, 6)])
    body = WORK / 'body.pdf'
    document = SimpleDocTemplate(str(body), pagesize=(612, 792), rightMargin=60, leftMargin=60,
                                 topMargin=54, bottomMargin=48, title='After the credits',
                                 author='Aashir Javed')
    document.build(story, onFirstPage=header, onLaterPages=header)
    reader = PdfReader(body)
    if len(reader.pages) != len(pages):
        raise ValueError(f'Layout overflow: {len(reader.pages)} pages for {len(pages)} planned pages. Inspect body.pdf.')
    # Carry forward the submitted proposal without inspecting its protected statement.
    original = ROOT / 'proposal' / 'After_the_Credits_Project_Plan.pdf'
    proposal = PdfReader(original)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    for page in proposal.pages:
        writer.add_page(page)
    writer.add_metadata({'/Title': 'After the credits: personalized recommendations with limited rating history',
                         '/Author': 'Aashir Javed', '/Subject': 'MAT 422 final project',
                         '/Creator': '', '/Producer': ''})
    destination = OUT / 'After_the_Credits_Final_Report.pdf'
    with destination.open('wb') as handle:
        writer.write(handle)
    final = PdfReader(destination)
    unchanged = all(a.get_contents().get_data() == b.get_contents().get_data()
                    for a, b in zip(proposal.pages, final.pages[-len(proposal.pages):]))
    if not unchanged:
        raise ValueError('The appended proposal page streams changed.')
    audit = {'body_pages': len(reader.pages), 'appended_proposal_pages': len(proposal.pages),
             'total_pages': len(final.pages), 'proposal_page_streams_unchanged': unchanged,
             'proposal_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
             'report_sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    (WORK / 'build_check.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
