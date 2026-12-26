// Render the real Markdown experiment outputs in a local, offline browser page.
// Run from any directory with: node scripts/capture_results.cjs
// Set EDGE_PATH, PLAYWRIGHT_PATH and V1_PYTHON to override local defaults.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const { execFileSync } = require('node:child_process');
const assert = require('node:assert/strict');
const ROOT = path.resolve(__dirname, '..');
const dest = path.join(ROOT, 'docs', 'images');
const bundled = path.join(require('node:os').homedir(), '.cache', 'codex-runtimes',
  'codex-primary-runtime', 'dependencies', 'node', 'node_modules', 'playwright');
const {chromium} = require(process.env.PLAYWRIGHT_PATH ||
  (fs.existsSync(bundled) ? bundled : 'playwright'));
const edge = process.env.EDGE_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const py = process.env.V1_PYTHON || (fs.existsSync('D:/Anaconda3/python.exe') ?
  'D:/Anaconda3/python.exe' : 'python');
const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const read = name => fs.readFileSync(path.join(ROOT, 'results', name), 'utf8').replaceAll('\r', '');
const match = (s, re) => {const found = s.match(re); assert.ok(found, 'Check report format: ' + re); return found[1];};
function tables(s) {
  return s.split(/\n\s*\n/).filter(p => p.startsWith('|')).map(p =>
    p.trim().split('\n').filter(row => !row.startsWith('|---')).map(row =>
      row.slice(1, -1).split('|').map(t => t.trim())));
}
const css = `
* { box-sizing: border-box }
body { background:#fff; margin:0; color:#142e42;
  font-family:"Segoe UI","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
  font-size:21px; line-height:1.45; font-variant-numeric:tabular-nums }
main { width:1400px; padding:36px 54px 32px; border-top:7px solid #0d766f }
header,footer,.sub { display:flex; justify-content:space-between; align-items:baseline; gap:18px }
header { color:#0c6d65; font-weight:600; font-size:19px; letter-spacing:.8px }
header span,footer { color:#52687b; font-size:17px; font-weight:400; letter-spacing:0 }
h1 { font-size:39px; margin:18px 0 9px; line-height:1.3; font-weight:700 }
.sub { color:#3e5669; margin:0 0 22px; font-size:21px }
table { border-collapse:collapse; width:100%; border-bottom:2px solid #a6b9c2; text-align:right }
th,td { padding:12px 14px; white-space:nowrap }
th { font-weight:600; font-size:19px; background:#eaf1f5; color:#25465a }
td { font-size:22px; border-top:1px solid #dce5e9 }
td:first-child,th:first-child,.gate td:nth-child(2),.gate th:nth-child(2) { text-align:left }
.unet td:nth-child(7),.gate td:nth-child(4) { background:#e6f5f1; color:#05655c; font-weight:700 }
.unet tr:nth-child(odd) td,.gate tr:nth-child(4n+1) td { border-top:2px solid #afc1ca }
.gate .best td:nth-child(2),.gate .best td:nth-child(4) { color:#00594e; font-weight:700 }
.gate .best td:nth-child(4) { background:#bce7dc }
.note { margin:21px 0 0; padding-left:17px; border-left:4px solid #169484 }
.note strong { color:#08685e; font-weight:600 }
.note p { margin:4px 0 0; font-size:19px; line-height:1.6; color:#385268 }
footer { border-top:1px solid #cddce3; margin-top:23px; padding-top:15px }
`;
function report({number, file, title, subtitle, method, rows, kind, note, caveat, env}) {
  const [head, ...body] = rows;
  assert(body.every(row => row.length === head.length));
  const labels = head.map(h => '<th scope="col">'+esc(h)+'</th>').join('');
  const records = body.map(row => {
    const isBest = kind === 'gate' && parseFloat(row[3]) === Math.max(...body
      .filter(other => other[0] === row[0]).map(other => parseFloat(other[3])));
    return '<tr class="'+(isBest?'best':'')+'">'+row.map(v => '<td>'+esc(v)+'</td>').join('')+'</tr>';
  }).join('');
  return `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>${css}</style>
  <main><header>LUDB　/　实验 ${esc(number)}<span>${esc(file)}</span></header>
  <h1>${esc(title)}</h1>
  <div class="sub"><span>${esc(subtitle)}</span><span>${esc(method)}</span></div>
  <table class="${kind}"><thead><tr>${labels}</tr></thead><tbody>${records}</tbody></table>
  <div class="note"><strong>${esc(note)}</strong><p>${esc(caveat)}</p></div>
  <footer><span>公开数据　PhysioNet · LUDB 1.0.1</span><span>${esc(env)}</span></footer></main></html>`;
}

function unet() {
  const md = read('unet_eval.md');
  const [masked, whole] = tables(md).filter(t => t[0][0]==='边界');
  assert.equal(masked.length, 7); assert.equal(whole.length, 7);
  const meanF1 = table => {
    const scores = table.slice(1).map(r => {
      const [tp,fp,fn] = r.slice(1,4).map(Number);
      const f1 = 2*tp / (2*tp + fp + fn) * 100;
      assert.equal(f1.toFixed(2)+'%', r[6]);
      return f1;
    });
    return (scores.reduce((a,b) => a+b) / scores.length).toFixed(2) + '%';
  };
  const nTrain = match(md,/中的 (\d+) 条记录上训练/);
  const nVal = match(md,/按 (\d+) 条验证/);
  const nTest = match(md,/另外 (\d+) 条记录上评测/);
  const epoch = match(md,/选择第 (\d+) 轮/);
  const tol = match(md,/严格小于 (\d+ ms)/);
  const hardware = match(md,/硬件为 ([^，]+)，/);
  const torch = match(md,/，(PyTorch [^。]+)。/);
  return report({number:'01', file:'results/unet_eval.md', title:'一维 U-Net 在 II 导联上的波形边界定位',
    subtitle:`训练 ${nTrain} 条　验证 ${nVal} 条　评测 ${nTest} 条　选用第 ${epoch} 轮权重`,
    method:`一对一匹配　绝对误差 < ${tol}`,
    rows:masked, kind:'unet', env:hardware+'　/　'+torch,
    note:`六项 F1 的均值为 ${meanF1(masked)}。同一模型保留完整信号时，均值为 ${meanF1(whole)}。`,
    caveat:'表中输入按专家标注的首尾边界置零，限于离线评测。误差为参考时刻减预测时刻，正值表示预测偏早。'});
}

function v1() {
  const md = read('v1_gate.md');
  const [head, ...values] = tables(md).find(t => t[0][0]==='数据');
  const selected = values.filter(r => r[0]==='LUDB140').map(r => r.slice(1));
  assert.equal(selected.length, 8);
  const methodT = match(md,/\*\*T 为 (\d+ ms)\*\*/);
  const count = row => row[2].split('/').map(k => Number(k.trim()));
  const [base, , single] = selected;
  const [hit0, n] = count(base);
  const [hit1] = count(single);
  const numRecords = base[6].split('/').reduce((a,b) => a+Number(b), 0);
  for (const row of selected) {
    const [hit, total] = count(row);
    assert.equal(total,n);
    assert.equal((100*hit/total).toFixed(2)+'%',row[3]);
    assert.equal(hit, count(selected.find(v => v[0]===row[0]))[0] + Number(row[4])-Number(row[5]));
  }
  const env = execFileSync(py, ['-B','-X','utf8','-c',
    "import platform, importlib.metadata as m; print('Python',platform.python_version(),' /  scikit-learn',m.version('scikit-learn'))"],
    {encoding:'utf8',windowsHide:true}).trim();
  return report({number:'02', file:'results/v1_gate.md', title:'II 导联引导下的 V1 导联 P 峰选择',
    subtitle:`LUDB140　${numRecords} 条可评分记录　${n} 拍有完整 P 波参考`,
    method:`LUDB60 拟合　固定阈值 ${methodT}`,
    rows:[head.slice(1), ...selected], kind:'gate', env,
    note:`${base[0]} 下，单阈值规则比 p2 净多命中 ${hit1-hit0} 拍，命中率提高 ${(100*(hit1-hit0)/n).toFixed(2)} 个百分点。`,
    caveat:'上游使用专家 QRS 锚点和前后邻拍。命中还要求落在人工 P 波区间及评分域内。记录的改善、退步和持平均相对 p2 计算。'});
}

async function run() {
  const inputs = [['unet-results.png',unet()],['v1-results.png',v1()]];
  fs.mkdirSync(dest,{recursive:true});
  const browser = await chromium.launch({headless:true, executablePath:fs.existsSync(edge)?edge:undefined,
    args:['--disable-background-networking','--disable-sync']});
  try {
    const page = await browser.newPage({viewport:{width:1400,height:1000}, offline:true, deviceScaleFactor:1});
    for (const [name,html] of inputs) {
      await page.setContent(html);
      const main = page.locator('main');
      const size = await main.evaluate(async el=>{
        await document.fonts.ready;
        return [el.scrollWidth,el.scrollHeight,el.querySelector('table').clientWidth];
      });
      assert(size[0]===1400 && size[2]<=1292, JSON.stringify(size));
      await main.screenshot({path:path.join(dest,name)});
      console.log(name, size[0], size[1]);
    }
    await page.goto(pathToFileURL(path.join(ROOT,'docs','method.html')).href);
    await page.locator('main').screenshot({path:path.join(dest,'method.png')});
    const command = ['-B', '-X', 'utf8', 'research_agent/agent.py', 'run'];
    const stdout = execFileSync(py, command, {cwd: ROOT, encoding:'utf8', windowsHide:true});
    await page.setContent(`<!doctype html><html lang="zh-CN"><meta charset="utf-8">
      <style>
      body{margin:0;color:#142e42;font:22px/1.7 "Microsoft YaHei",sans-serif}
      main{border-top:7px solid #0d766f;padding:32px 48px 40px}
      h1{font-size:32px;margin:0 0 10px}
      code{color:#07675f}
      pre{margin:20px 0 0;background:#f2f6f7;padding:24px;white-space:pre-wrap;
          font:21px/1.85 Consolas,"Microsoft YaHei",sans-serif}
      </style>
      <main><h1>查新 Agent 的运行输出</h1><code>python ${command.join(' ')}</code>
      <pre>${esc(stdout.trim())}</pre></main></html>`);
    await page.locator('main').screenshot({path:path.join(dest,'agent.png')});
    for (const width of [1280,375]) {
      await page.setViewportSize({width,height:920});
      await page.goto(pathToFileURL(path.join(ROOT,'docs','review.html')).href);
      const total = await page.locator('#cases').evaluate(el=>JSON.parse(el.textContent).length);
      assert.equal(total,10);
      for (let i=0;i<total;i++) {
        assert(await page.locator('#ans').isHidden());
        await page.locator('[data-pick=p2]').click();
        assert((await page.locator('#ans').innerText()).includes('专家峰位'));
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
        assert.equal(await page.locator('#chart path').count(),2);
        if(i<total-1) await page.locator('#next').click();
      }
      assert(await page.locator('#next').isDisabled());
      console.log('Verified', total, 'examples at width',width);
    }
  } finally { await browser.close(); }
}
run().catch(e => { console.error(e); process.exitCode=1; });
