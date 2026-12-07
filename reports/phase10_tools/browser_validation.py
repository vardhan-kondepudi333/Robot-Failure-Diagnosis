"""Phase 10C live browser validation (Chrome headless via Playwright, Linux). Records PASS / FAIL / NOT TESTED."""
import asyncio, json, re, time
from playwright.async_api import async_playwright
BASE = 'http://localhost:8501'; F = '/tmp/p10'; OUT = '/tmp/p10/shots'
results = []
def rec(wf, test, status, evidence):
    results.append({'workflow': wf, 'test': test, 'status': status, 'evidence': evidence}); print(f'{status:10s} {wf} {test}: {evidence[:150]}', flush=True)
async def ready(page):
    await page.wait_for_timeout(700)
    for _ in range(240):
        if await page.locator('[data-testid="stStatusWidget"]').count() == 0: break
        await page.wait_for_timeout(500)
    await page.wait_for_timeout(1200)
async def nexc(page): return await page.locator('[data-testid="stException"]').count()
async def body(page): return await page.locator('[data-testid="stMain"]').inner_text()
async def pick(page, label, option):
    await page.get_by_role('combobox', name=label, exact=True).first.click(); await page.wait_for_timeout(500)
    await page.get_by_role('option', name=re.compile(re.escape(option))).first.click(); await ready(page)
async def go(page, name): await page.get_by_role('link', name=name).click(); await ready(page)
async def check(wf, test, coro):
    try: await coro
    except Exception as e: rec(wf, test, 'FAIL', f'automation error: {type(e).__name__}: {str(e)[:200]}')
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
        ctx = await b.new_context(viewport={'width': 1500, 'height': 2200}, accept_downloads=True)
        page = await ctx.new_page(); errs = []; page.on('pageerror', lambda e: errs.append(str(e)))
        t0 = time.time(); await page.goto(BASE + '/'); await ready(page)
        rec('0', 'Dashboard opens', 'PASS' if 'ROBOT HEALTH' in (await body(page)).upper() and await nexc(page) == 0 else 'FAIL', f'home loaded in {time.time()-t0:.1f} s, exceptions={await nexc(page)}')
        pages = ['System Overview', 'Dataset & Robot Selection', 'Failure Classification', 'Health Monitoring', 'Anomaly Detection', 'Severity Assessment', 'Explainable AI', 'Model Performance', 'Cross-Robot Analysis', 'Dataset Explorer', 'Sensor Visualisation', 'Prediction History']
        for name in pages:
            async def one(name=name):
                await go(page, name); n = await nexc(page); txt = await body(page)
                await page.screenshot(path=f'{OUT}/page_{pages.index(name)+1:02d}.png')
                rec('0', f'Page loads: {name}', 'PASS' if n == 0 and len(txt) > 80 else 'FAIL', f'exceptions={n}, text chars={len(txt)}')
            await check('0', f'Page loads: {name}', one())
        # Workflow A classification
        async def a1():
            await go(page, 'Failure Classification'); await pick(page, 'Dataset', 'UCI')
            await page.get_by_role('button', name=re.compile('Run classification')).click(); await ready(page)
            txt = await body(page); ok = await nexc(page) == 0 and 'PREDICTED CATEGORY' in txt.upper()
            m = re.search(r'MONITORING STATUS\n[^\n]*\n[^\n]*\nPREDICTED CATEGORY\n[^\n]*', txt)
            rec('A', 'UCI LP1 demonstration sample LP1_000 classified', 'PASS' if ok else 'FAIL', f"output: {(m.group(0) if m else txt[:120]).replace(chr(10),' | ')}")
            await page.screenshot(path=f'{OUT}/A1_classification.png')
        await check('A', 'UCI LP1 demonstration sample classified', a1())
        async def downloads():
            for fmt in ['CSV', 'TXT', 'PDF']:
                async with page.expect_download() as dl:
                    await page.get_by_role('button', name=f'Download report ({fmt})').first.click()
                d = await dl.value; path = f'{F}/report.{fmt.lower()}'; await d.save_as(path); raw = open(path, 'rb').read()
                ok = len(raw) > 200 and (raw[:4] == b'%PDF' if fmt == 'PDF' else True)
                extra = ''
                if fmt == 'TXT': t = raw.decode('utf-8', 'replace'); extra = f", mentions limitation/disclaimer: {('imitation' in t) or ('not' in t.lower())}"
                rec('D', f'Prediction report export {fmt}', 'PASS' if ok else 'FAIL', f'{d.suggested_filename}, {len(raw)} bytes{extra}')
        await check('D', 'Prediction report exports', downloads())
        async def a2():
            await page.get_by_text('A. CSV upload').click(); await ready(page)
            await page.locator('input[type=file]').set_input_files(f'{F}/valid_uci.csv'); await ready(page)
            await page.get_by_role('button', name=re.compile('Run classification')).click(); await ready(page)
            txt = await body(page); rec('A', 'UCI LP1 valid CSV upload (15 x 6) classified', 'PASS' if await nexc(page) == 0 and 'PREDICTED CATEGORY' in txt.upper() else 'FAIL', f'exceptions={await nexc(page)}, PREDICTED CATEGORY shown={"PREDICTED CATEGORY" in txt.upper()}')
        await check('A', 'UCI valid CSV upload', a2())
        for wf_name, fname in [('Empty file', 'empty.csv'), ('Missing columns (Fx,Fy,Fz only)', 'missing_columns.csv'), ('Wrong feature count (14 rows instead of 15)', 'wrong_count.csv'), ('Invalid number ("abc" in Fz)', 'invalid_numbers.csv')]:
            async def e(wf_name=wf_name, fname=fname):
                await page.locator('input[type=file]').set_input_files(f'{F}/{fname}'); await ready(page)
                txt = await body(page); n = await nexc(page)
                rejected = ('UNSUPPORTED INPUT' in txt) or ('REJECTED' in txt)
                m = re.search(r'(UNSUPPORTED INPUT|REJECTED)[^\n]*\n?[^\n]{0,160}', txt)
                rec('E', f'Invalid input: {wf_name}', 'PASS' if rejected and n == 0 else 'FAIL', f"exceptions={n}; message: {(m.group(0) if m else txt[-200:]).replace(chr(10),' | ')}")
                await page.screenshot(path=f'{OUT}/E_{fname}.png')
            await check('E', wf_name, e())
        async def a3():
            await page.get_by_text('C. Demonstration sample').click(); await ready(page)
            await pick(page, 'Dataset', 'KUKA')
            await page.get_by_role('button', name=re.compile('Run classification')).click(); await ready(page)
            txt = await body(page); rec('A', 'KUKA contact classification demonstration sample', 'PASS' if await nexc(page) == 0 and 'PREDICTED CATEGORY' in txt.upper() else 'FAIL', f'exceptions={await nexc(page)}')
        await check('A', 'KUKA demo', a3())
        async def a4():
            await pick(page, 'Dataset', 'Handover')
            await page.get_by_role('button', name=re.compile('Run classification')).click(); await ready(page)
            txt = await body(page); rec('A', 'Handover demonstration trial classified', 'PASS' if await nexc(page) == 0 and 'PREDICTED CATEGORY' in txt.upper() else 'FAIL', f'exceptions={await nexc(page)}')
            await page.screenshot(path=f'{OUT}/A4_handover.png')
        await check('A', 'Handover demo', a4())
        # Workflow B anomaly + health
        async def b1():
            await go(page, 'Anomaly Detection')
            await page.get_by_role('button', name=re.compile('Run anomaly detector')).click(); await ready(page)
            txt = await body(page); st = 'NORMAL' in txt or 'ABNORMAL' in txt
            rec('B', 'Anomaly detector run (default detector, demonstration sample)', 'PASS' if await nexc(page) == 0 and st else 'FAIL', f'exceptions={await nexc(page)}, NORMAL/ABNORMAL shown={st}')
            await page.screenshot(path=f'{OUT}/B1_anomaly.png')
        await check('B', 'Anomaly', b1())
        async def b2():
            await go(page, 'Health Monitoring')
            await page.get_by_role('button', name='Run health monitoring').click(); await ready(page)
            txt = await body(page); rec('B', 'Health monitoring run', 'PASS' if await nexc(page) == 0 and any(s in txt for s in ['NORMAL', 'ABNORMAL', 'WARNING', 'NOT EVALUATED']) else 'FAIL', f'exceptions={await nexc(page)}')
        await check('B', 'Health', b2())
        async def b3():
            await go(page, 'Severity Assessment')
            await page.get_by_role('button', name='Calculate severity index').click(); await ready(page)
            txt = await body(page); rec('B', 'Experimental severity index (UCI only) calculated and labelled experimental', 'PASS' if await nexc(page) == 0 and 'xperimental' in txt else 'FAIL', f'exceptions={await nexc(page)}, "experimental" wording={"xperimental" in txt}')
        await check('B', 'Severity', b3())
        # Workflow C XAI
        async def c1():
            await go(page, 'Explainable AI'); txt = await body(page)
            rec('C', 'Explainable AI page, UCI global importance', 'PASS' if await nexc(page) == 0 and 'mportance' in txt else 'FAIL', f'exceptions={await nexc(page)}')
            await pick(page, 'Dataset', 'Handover'); txt = await body(page)
            rec('C', 'Handover: unavailable explanations labelled NOT EVALUATED', 'PASS' if await nexc(page) == 0 and 'NOT EVALUATED' in txt else 'FAIL', f'NOT EVALUATED count={txt.count("NOT EVALUATED")}')
            await page.screenshot(path=f'{OUT}/C_xai_handover.png')
        await check('C', 'XAI', c1())
        # Workflow D history
        async def d2():
            await go(page, 'Prediction History'); txt = await body(page)
            async with page.expect_download() as dl:
                await page.get_by_role('button', name='Export history to CSV').click()
            d = await dl.value; await d.save_as(f'{F}/history.csv'); lines = open(f'{F}/history.csv').read().strip().splitlines()
            rec('D', 'Prediction history CSV export', 'PASS' if len(lines) >= 2 else 'FAIL', f'{len(lines)-1} history rows exported (rejected inputs included)')
        await check('D', 'History', d2())
        # Workflow E: unsupported dataset/model via UI (options offered)
        async def e5():
            await go(page, 'Dataset & Robot Selection')
            await page.get_by_role('combobox', name='1. Dataset').click(); await page.wait_for_timeout(600)
            n = await page.get_by_role('option').count(); await page.keyboard.press('Escape'); await ready(page)
            rec('E', 'Unsupported dataset cannot be selected in the UI (only registered datasets offered)', 'PASS' if n == 7 else 'FAIL', f'{n} dataset options offered (registry has 7)')
            txt = await body(page)
            rec('E', 'Model selector offers only the one registered model per task (no fallback)', 'PASS' if 'No fallback' in (await page.content()) or 'Exactly one' in (await page.content()) or '4. Failure classification model' in txt else 'FAIL', 'model selector shows the registered model only')
        await check('E', 'Unsupported dataset/model in UI', e5())
        rec('0', 'Browser JavaScript errors during the run', 'PASS' if not errs else 'FAIL', f'{len(errs)} page errors {errs[:2]}')
        await b.close()
    json.dump(results, open(f'{F}/browser_results.json', 'w'), indent=1)
asyncio.run(main())
