import { useMemo, useState } from 'react';
import { Segment } from '../../components/Controls';
import { Formula } from '../../components/Formula';
import { Matrix } from '../../components/Matrix';
import { Rich, Tex } from '../../components/Tex';
import { chapterUrl } from '../../content/book';
import {
  crossMyths,
  crossSources,
  crossSteps,
  SOURCE_WORDS,
  TARGET_WORDS,
} from '../../content/cross';
import { computeExperiment, formatNumber as fmt } from '../../math/attention';
import {
  changedCells,
  CROSS_SOURCE,
  crossAttention,
  crossExperiment,
  SOURCE_MODES,
  type CrossEdit,
  type SourceMode,
} from '../../math/cross';
import { CROSS_STEP_COUNT, initialCross, type ExperimentState } from '../../state/experiment';
import { CrossDiagram } from './CrossDiagram';
import { LOCALE, T } from '../../i18n';
import { Tx } from '../../i18n/jsx';
import '../../styles/lesson.css';
import '../../styles/multihead.css';
import '../../styles/experiment.css';

const vector = (values: number[]) => `[${values.map((value) => fmt(value)).join(', ')}]`;
const list = (items: (string | number)[]) => (items.length ? items.join(T('、')) : T('无'));
const SOURCE_LABEL: Record<SourceMode, string> = {
  plain: T('3 个 token'),
  masked: T('补 1 个 PAD，屏蔽'),
  unmasked: T('补 1 个 PAD，不屏蔽'),
};

type Spread = 'none' | 'one' | 'all';
const SPREAD_OPTIONS: { value: Spread; label: string }[] = [
  { value: 'none', label: T('O 都不变') },
  { value: 'one', label: T('只有一行 O 会变') },
  { value: 'all', label: T('O 的每一行都会变') },
];

interface Props {
  state: ExperimentState;
  onState: (state: ExperimentState) => void;
  onJump: (step: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  reducedMotion: boolean;
  onOpenSingleHead: () => void;
}

export function CrossAttentionLesson({
  state,
  onState,
  onJump,
  playing,
  onTogglePlay,
  reducedMotion,
  onOpenSingleHead,
}: Props) {
  const { step, query, source, edit } = state.cross;
  const hide = !state.view.explanations;
  const [draft, setDraft] = useState<CrossEdit>(() =>
    edit.delta ? edit : { side: 'source', row: 0, delta: 1.5 },
  );
  const [prediction, setPrediction] = useState<Spread | null>(null);
  const [verified, setVerified] = useState(false);
  const [recallOpen, setRecallOpen] = useState(false);

  const result = useMemo(
    () => crossExperiment(source, edit.delta ? edit : undefined),
    [source, edit],
  );
  const baseline = useMemo(() => crossExperiment(source), [source]);
  // Same weights, Q taken from the source as well and no mask: bidirectional self-attention.
  const equivalence = useMemo(() => {
    const cross = crossAttention(CROSS_SOURCE, CROSS_SOURCE);
    const self = computeExperiment(CROSS_SOURCE, 0, 0, false, true);
    return Math.max(
      ...cross.output.flatMap((row, i) => row.map((x, d) => Math.abs(x - self.output[i][d]))),
    );
  }, []);

  const tgt = TARGET_WORDS.length;
  const src = result.source.length;
  const real = CROSS_SOURCE.length;
  const sourceWords = SOURCE_WORDS.slice(0, src);
  const targetLabels = TARGET_WORDS.map((word, i) => `t${i} ${word}`);
  const update = (patch: Partial<ExperimentState['cross']>) =>
    onState({ ...state, cross: { ...state.cross, ...patch } });
  const padWeight = src > real ? result.probabilities[query][real] : 0;
  const leading = result.probabilities[query].reduce(
    (best, p, j, row) => (p > row[best] ? j : best),
    0,
  );

  const explanation = [
    T(
      '编码器已经把整句源文“Hello World !”读完，每个源 token 留下一行输出，合成 $H_{\\mathrm{enc}}$。解码器这边已经写出了 {#0}，它们在这一层的隐藏状态是 $H_{\\mathrm{dec}}$。交叉注意力用解码器状态生成 Q，用编码器输出生成 K 和 V。观察 t{#1}“{#2}”：它的 Q = {#3}。',
      TARGET_WORDS.map((word) => `“${word}”`).join(T('、')),
      query,
      TARGET_WORDS[query],
      vector(result.q[query]),
    ),
    T(
      '拿 t{#0} 的 Q 分别和每个源 token 的 K 做点积，再除以 $\\sqrt{2}$。S 有 {#1} 行（目标位置）、{#2} 列（源句 token），不是方阵：两条序列本来就不必一样长。',
      query,
      tgt,
      src,
    ),
    [
      T(
        '源句在解码开始前就整句已知，对它来说没有“未来”，所以交叉注意力不加因果 Mask：t{#0} 能读全部 {#1} 个源 token。防止偷看目标句后文的，是解码器里另一层带因果 Mask 的自注意力。Softmax 仍沿 Key 轴（源句）逐行归一化，这一行权重最高的是“{#2}”，为 {#3}%。',
        query,
        real,
        SOURCE_WORDS[leading],
        (result.probabilities[query][leading] * 100).toFixed(1),
      ),
      source === 'masked'
        ? T(
            '源句补了 1 个 <pad> 凑长度，padding mask 把它的分数设为 $-\\infty$，权重为 0，结果和不补齐时完全一样。',
          )
        : source === 'unmasked'
          ? T(
              '源句补了 1 个 <pad> 却没有屏蔽：它分走了 {#0}% 的权重，输出也跟着变了。',
              (padWeight * 100).toFixed(1),
            )
          : '',
    ]
      .filter(Boolean)
      .join(LOCALE === 'zh' ? '' : ' '),
    T(
      '用 P 的这一行给各源 token 的 V 加权求和，得到 O[{#0}] = {#1}。O 有 {#2} 行，与目标位置一一对应；源句多长都不影响 O 的形状。之后 O 进入解码器的残差相加，再交给 FFN。',
      query,
      vector(result.output[query]),
      tgt,
    ),
    T(
      '两种 Attention 公式完全相同，差别只在 Q 与 K、V 从哪里来，以及要不要因果 Mask。核对：让 Q 也取自源句、不加 Mask，交叉注意力就与双向自注意力逐位相同（最大差 {#0}）。生成时编码器输出不变，所以每层交叉注意力的 K、V 只要算一次，之后每个 Decode 步骤都可以复用；自注意力的 KV 缓存则每步追加一行。',
      equivalence === 0 ? '0' : equivalence.toExponential(1),
    ),
  ];

  const shapeRows: [string, string, string][] = [
    ['Q', '[3, 2]', `[${tgt}, 2]`],
    ['K, V', '[3, 2]', `[${src}, 2]`],
    ['S, P', '[3, 3]', `[${tgt}, ${src}]`],
    ['O', '[3, 2]', `[${tgt}, 2]`],
  ];
  const shapeStep = [0, 2, 2, 3, -1][step];

  // Intervention experiment: compare the executed edit with no edit at all.
  const changed = useMemo(
    () => ({
      scores: changedCells(result.masked, baseline.masked),
      probabilities: changedCells(result.probabilities, baseline.probabilities),
      output: changedCells(result.output, baseline.output),
    }),
    [result, baseline],
  );
  const rowsChanged = (cells: boolean[][]) =>
    cells.flatMap((row, i) => (row.some(Boolean) ? [i] : []));
  const colsChanged = (cells: boolean[][]) =>
    cells[0].flatMap((_, j) => (cells.some((row) => row[j]) ? [j] : []));
  const outputRows = rowsChanged(changed.output);
  const actual: Spread = !outputRows.length ? 'none' : outputRows.length === tgt ? 'all' : 'one';
  const draftRows = draft.side === 'source' ? sourceWords : TARGET_WORDS;
  const draftPending =
    draft.delta !== edit.delta || draft.side !== edit.side || draft.row !== edit.row;

  function changeSource(next: SourceMode) {
    setVerified(false);
    setPrediction(null);
    setDraft((d) => (d.side === 'source' && d.row >= real ? { ...d, row: 0 } : d));
    update({ source: next, edit: initialCross().edit });
  }
  function verify() {
    update({ edit: draft, step: 3 });
    setVerified(true);
  }

  return (
    <>
      <section
        className="lesson-panel cross-panel"
        aria-label={T('交叉注意力：Q 来自解码器，K、V 来自编码器')}
      >
        <div className="lesson-panel-heading">
          <div>
            <span className="lesson-eyebrow">
              {T('原书第 9.9 节 · Encoder–Decoder 的 Cross-Attention')}
            </span>
            <h2>{T('翻译时，解码器怎样读源句：Q 来自解码器，K、V 来自编码器。')}</h2>
          </div>
          <span className="lesson-progress">
            {step + 1} / {CROSS_STEP_COUNT}
          </span>
        </div>
        <div className="mh-settings">
          <div className="mh-segment" role="group" aria-label={T('源句')}>
            <span>{T('源句')}</span>
            {SOURCE_MODES.map((mode) => (
              <button key={mode} aria-pressed={source === mode} onClick={() => changeSource(mode)}>
                {SOURCE_LABEL[mode]}
              </button>
            ))}
          </div>
        </div>
        <div className="lesson-steps" aria-label={T('交叉注意力步骤')}>
          {crossSteps.map((item, i) => (
            <button
              key={item.name}
              aria-current={step === i ? 'step' : undefined}
              onClick={() => onJump(i)}
            >
              <span>{i + 1}</span>
              {item.name}
            </button>
          ))}
        </div>
        <div className="lesson-columns">
          <div className="diagram-panel">
            <div className="diagram-caption">
              <strong>{T('两条序列，一次 Attention')}</strong>
              <span>{T('点选右侧的目标位置')}</span>
            </div>
            <CrossDiagram
              result={result}
              step={step}
              query={query}
              onQuery={(q) => update({ query: q })}
            />
            <table className="mh-shapes" aria-label={T('自注意力与交叉注意力的形状对照')}>
              <thead>
                <tr>
                  <th>{T('张量')}</th>
                  <th>{T('自注意力（单头实验）')}</th>
                  <th>{T('交叉注意力（本例）')}</th>
                </tr>
              </thead>
              <tbody>
                {shapeRows.map(([name, self, cross], i) => (
                  <tr key={name} className={i === shapeStep ? 'current' : ''}>
                    <th scope="row">{name}</th>
                    <td>{self}</td>
                    <td>{cross}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lesson-reading">
            <div className="lesson-reading-top">
              <span>{T('跟着一个目标位置看')}</span>
              <button
                onClick={() =>
                  onState({
                    ...state,
                    view: { ...state.view, explanations: !state.view.explanations },
                  })
                }
              >
                {hide ? T('显示说明') : T('隐藏说明')}
              </button>
            </div>
            <div className="lesson-tokens" role="group" aria-label={T('选择观察的目标位置')}>
              {TARGET_WORDS.map((word, i) => (
                <button key={word} aria-pressed={query === i} onClick={() => update({ query: i })}>
                  <small>t{i}</small>
                  <strong>{word}</strong>
                  {query === i && <span>{T('正在观察')}</span>}
                </button>
              ))}
            </div>
            <p className="lesson-token-note">
              {T(
                '翻译的例子只用来标注位置；隐藏状态是二维教学数字，投影参数借用单头实验的 W，真实模型的交叉注意力层有自己的一套参数。',
              )}
            </p>
            <h3>{crossSteps[step].title}</h3>
            {hide ? (
              <div className="lesson-recall">
                <strong>{T('先自己说一遍')}</strong>
                <p>
                  <Rich text={crossSteps[step].prompt} />
                </p>
              </div>
            ) : (
              <p className="lesson-explanation">
                <Rich text={explanation[step]} />
              </p>
            )}

            {step === 0 && (
              <div className="cross-matrices">
                <Matrix
                  name="H_dec"
                  data={result.target}
                  tone="query"
                  rowLabels={targetLabels}
                  row={query}
                />
                <Matrix
                  name="Q"
                  data={result.q}
                  tone="query"
                  rowLabels={targetLabels}
                  row={query}
                />
                <Matrix name="H_enc" data={result.source} tone="key" rowLabels={sourceWords} />
                <Matrix name="K" data={result.k} tone="key" rowLabels={sourceWords} />
                <Matrix name="V" data={result.v} tone="value" rowLabels={sourceWords} />
              </div>
            )}

            {step === 1 && (
              <div className="lesson-score-table">
                <div className="lesson-vector-label">
                  {Tx('当前 Q[{#0}] = {#1}', query, <code>{vector(result.q[query])}</code>)}
                </div>
                <table aria-label={T('目标位置与各源 token 的点积')}>
                  <thead>
                    <tr>
                      <th>{T('源 token')}</th>
                      <th>{T('对应相乘再相加')}</th>
                      <th>{Tx('÷ {#0} 后', <Tex tex="\sqrt{2}" />)}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.k.map((key, j) => (
                      <tr key={j}>
                        <th scope="row">
                          {sourceWords[j]}
                          <small>
                            K[{j}] {vector(key)}
                          </small>
                        </th>
                        <td>
                          {result.q[query]
                            .map((q, d) => `(${fmt(q)})×(${fmt(key[d])})`)
                            .join(' + ')}
                          <strong> = {fmt(result.rawScores[query][j])}</strong>
                        </td>
                        <td>{fmt(result.scores[query][j])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <Matrix
                  name="S"
                  data={result.scores}
                  tone="key"
                  row={query}
                  rowLabels={targetLabels}
                  columnLabels={sourceWords}
                  axesLabel="Q ↓ K →"
                />
              </div>
            )}

            {step === 2 && (
              <div className="lesson-mask">
                <div className="lesson-visibility cross-visibility">
                  {result.masked[query].map((score, j) => (
                    <div key={j} className={score === -Infinity ? 'blocked' : 'allowed'}>
                      <small>{T('源 {#0}', j)}</small>
                      <strong>{sourceWords[j]}</strong>
                      <span>
                        {score === -Infinity
                          ? T('× PAD，已屏蔽')
                          : j >= real
                            ? T('! PAD，没屏蔽')
                            : T('✓ 可以读')}
                      </span>
                      <code>
                        {fmt(result.scores[query][j])} → {fmt(score)}
                      </code>
                    </div>
                  ))}
                </div>
                <div className="lesson-proportions">
                  {result.probabilities[query].map((p, j) => (
                    <div className="lesson-proportion" key={j}>
                      <span>{sourceWords[j]}</span>
                      <div className="lesson-bar-track">
                        <div style={{ width: `${p * 100}%` }} />
                      </div>
                      <strong>{(p * 100).toFixed(1)}%</strong>
                      {result.masked[query][j] === -Infinity && <small>{T('已屏蔽')}</small>}
                    </div>
                  ))}
                  <div className="lesson-total">
                    {Tx(
                      '合计 {#0}% {#1}',
                      (result.probabilities[query].reduce((a, b) => a + b, 0) * 100).toFixed(0),
                      <span>{T('这一行 P 的和为 1')}</span>,
                    )}
                  </div>
                </div>
                <Matrix
                  name="P"
                  data={result.probabilities}
                  tone="probability"
                  heatmap
                  row={query}
                  rowLabels={targetLabels}
                  columnLabels={sourceWords}
                  axesLabel="Q ↓ K →"
                />
              </div>
            )}

            {step === 3 && (
              <div className="lesson-merge">
                <table aria-label={T('源 token 的加权贡献')}>
                  <thead>
                    <tr>
                      <th>{T('来源')}</th>
                      <th>{T('比例 × 内容 V')}</th>
                      <th>{T('贡献向量')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.v.map((value, j) => {
                      const p = result.probabilities[query][j];
                      return (
                        <tr key={j} className={p === 0 ? 'lesson-muted-row' : ''}>
                          <th scope="row">{sourceWords[j]}</th>
                          <td>
                            {fmt(p)} × {vector(value)}
                          </td>
                          <td>{vector(value.map((x) => x * p))}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <div className="lesson-result">
                  <span>{T('逐维相加')}</span>
                  <strong>
                    O[{query}] = {vector(result.output[query])}
                  </strong>
                  <small>{T('形状 [目标长度, d_v]，与源句长短无关')}</small>
                </div>
                <Matrix
                  name="O"
                  data={result.output}
                  tone="value"
                  row={query}
                  rowLabels={targetLabels}
                />
              </div>
            )}

            {step === 4 && (
              <div className="mh-detail">
                <table className="mh-table" aria-label={T('自注意力与交叉注意力对照')}>
                  <thead>
                    <tr>
                      <th />
                      <th>{T('自注意力（解码器）')}</th>
                      <th>{T('交叉注意力')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        [T('Q 来自'), T('同一序列 X'), T('解码器状态')],
                        [T('K、V 来自'), T('同一序列 X'), T('编码器输出')],
                        [T('S 的形状'), '[T, T]', '[T_tgt, T_src]'],
                        [T('Mask'), T('因果 Mask（+ PAD）'), T('只屏蔽源句 PAD')],
                        [T('生成时的 K、V'), T('每步追加一行'), T('只算一次，之后复用')],
                      ] as const
                    ).map(([label, self, cross]) => (
                      <tr key={label}>
                        <th scope="row">{label}</th>
                        <td>{self}</td>
                        <td>{cross}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mh-check" role="status">
                  {Tx(
                    '{#0} 让 Q 也取自源句、不加 Mask：交叉注意力与单头实验的双向自注意力（同一组 W）逐位相同，最大差 {#1}。',
                    equivalence === 0 ? '✓' : '≈',
                    equivalence === 0 ? '0' : equivalence.toExponential(1),
                  )}
                </p>
              </div>
            )}

            <div className="lesson-takeaway">
              <strong>{T('这一步，记住一句话')}</strong>
              <p>
                <Rich
                  text={hide ? T('先自己复述，再点击“显示说明”核对。') : crossSteps[step].takeaway}
                />
              </p>
            </div>
            <details className="lesson-formula">
              <summary>{T('公式与符号说明')}</summary>
              <Formula expression={crossSteps[step].formula} symbols={crossSteps[step].symbols} />
            </details>
            <a
              className="lesson-source"
              href={chapterUrl(crossSteps[step].chapter[1])}
              target="_blank"
              rel="noreferrer"
            >
              {Tx('对应原书：{#0} ↗', crossSteps[step].chapter[0])}
            </a>
          </div>
        </div>
        <div className="lesson-controls">
          <div>
            <button
              className="button secondary"
              disabled={step === 0}
              onClick={() => onJump(step - 1)}
            >
              {T('← 上一步')}
            </button>
            <button
              className="button primary"
              disabled={step === CROSS_STEP_COUNT - 1}
              onClick={() => onJump(step + 1)}
            >
              {step === CROSS_STEP_COUNT - 1
                ? T('已到最后一步')
                : T('下一步：{#0} →', crossSteps[step + 1].name)}
            </button>
          </div>
          <div>
            <button className="lesson-text-button" onClick={onOpenSingleHead}>
              {T('回看单头')}
            </button>
            <button className="lesson-text-button" onClick={() => onJump(0)}>
              {T('从头看')}
            </button>
            <button
              className="lesson-text-button"
              onClick={() => {
                setVerified(false);
                setPrediction(null);
                setDraft({ side: 'source', row: 0, delta: 1.5 });
                onState({ ...state, cross: initialCross() });
              }}
            >
              {T('恢复默认示例')}
            </button>
            <button
              className="lesson-text-button"
              aria-label={playing ? T('暂停交叉注意力演示') : T('播放交叉注意力演示')}
              onClick={onTogglePlay}
            >
              {playing ? T('Ⅱ 暂停') : T('▶ 自动逐步')}
            </button>
            <label>
              {T('速度')}
              <select
                aria-label={T('交叉注意力演示速度')}
                value={state.view.speed}
                onChange={(e) =>
                  onState({ ...state, view: { ...state.view, speed: Number(e.target.value) } })
                }
              >
                <option value="0.5">0.5×</option>
                <option value="1">1×</option>
                <option value="2">2×</option>
              </select>
            </label>
          </div>
        </div>
        {reducedMotion && (
          <p className="lesson-motion">{T('已遵循减少动态效果偏好；仅切换离散计算步骤。')}</p>
        )}
      </section>

      <section className="experiment-card cross-experiment" aria-label={T('交叉注意力干预实验')}>
        <div className="card-heading">
          <span className="section-kicker">{T('动手验证')}</span>
          <span className="pill">{T('固定权重')}</span>
        </div>
        <h2>{T('改一个 token 的隐藏状态，哪些目标位置的输出会变？')}</h2>
        <p>
          {T(
            '在投影之前，给选中那一行的第 0 维加上 Δ：改源句的一行，会同时改变它的 K 和 V；改目标的一行，只改变它的 Q。先预测，再执行。',
          )}
        </p>
        <Segment
          label={T('改哪一边')}
          options={['source', 'target'] as const}
          value={draft.side}
          onSelect={(side) => {
            setVerified(false);
            setDraft((d) => ({ ...d, side, row: 0 }));
          }}
          render={(side) =>
            side === 'source' ? T('源句（编码器输出的一行）') : T('目标（解码器状态的一行）')
          }
        />
        <Segment
          label={T('改哪一行')}
          options={draftRows.map((_, i) => i)}
          value={draft.row}
          onSelect={(row) => {
            setVerified(false);
            setDraft((d) => ({ ...d, row }));
          }}
          render={(row) => draftRows[row]}
        />
        <div className="range-heading">
          <label htmlFor="cross-delta">{T('偏移 Δ')}</label>
          <output htmlFor="cross-delta">{fmt(draft.delta)}</output>
        </div>
        <input
          id="cross-delta"
          type="range"
          min="-4"
          max="4"
          step="0.5"
          value={draft.delta}
          onChange={(e) => {
            setVerified(false);
            setDraft((d) => ({ ...d, delta: Number(e.target.value) }));
          }}
        />
        <div className="mh-predictions" role="group" aria-label={T('预测哪些输出会变化')}>
          {SPREAD_OPTIONS.map((option) => (
            <button
              key={option.value}
              aria-pressed={prediction === option.value}
              onClick={() => {
                setPrediction(option.value);
                setVerified(false);
              }}
            >
              {option.label}
            </button>
          ))}
        </div>
        <button
          className="button primary"
          disabled={!prediction || draft.delta === 0}
          onClick={verify}
        >
          {T('验证预测 →')}
        </button>
        <div className="prediction-feedback" role="status">
          {verified && !draftPending ? (
            <>
              {Tx(
                '{#0}S 里变了的格子在第 {#1} 列、第 {#2} 行；P 变化的行：{#3}；O 变化的行：{#4}。{#5}',
                prediction === actual ? T('预测正确。') : T('再对照一次：'),
                list(colsChanged(changed.scores).map((j) => sourceWords[j])),
                list(rowsChanged(changed.scores).map((i) => `t${i}`)),
                list(rowsChanged(changed.probabilities).map((i) => `t${i}`)),
                list(outputRows.map((i) => `t${i}`)),
                edit.side === 'target'
                  ? T(' 改目标的一行只改变它自己的 Q：S、P、O 都只变这一行，其他目标位置不受影响。')
                  : !result.keyMask[edit.row]
                    ? T(' 这一行是被屏蔽的 PAD：它的分数是 −∞、权重为 0，改它什么都不会变。')
                    : T(
                        ' 改源句的一行会改变这一列的 K 和 V：S 只变这一列，但每个目标位置都读整句源文，经过各行的 Softmax 归一化后，P 和 O 的每一行都变。',
                      ),
              )}
            </>
          ) : draft.delta === 0 ? (
            T('Δ 为 0 时没有可验证的变化。')
          ) : draftPending && edit.delta !== 0 ? (
            T('有待验证的改动；上方仍显示上一次执行的结果。')
          ) : (
            T('选择预测后点击验证。偏移限制在 [−4, 4]。')
          )}
        </div>
        {edit.delta !== 0 && (
          <button
            className="text-button"
            onClick={() => {
              update({ edit: initialCross().edit });
              setVerified(false);
            }}
          >
            {T('撤销干预（恢复 Δ = 0）')}
          </button>
        )}
      </section>

      <section className="recall-card">
        <div>
          <span className="section-kicker">{T('离开之前 · 试着复述')}</span>
          <h2>{T('不看图，讲清楚交叉注意力的 Q、K、V 从哪里来。')}</h2>
          <p>
            {T(
              '再解释：S 为什么不是方阵？交叉注意力为什么不用因果 Mask？改源句与改目标句，各影响哪些输出？',
            )}
          </p>
        </div>
        <button
          className="button secondary"
          aria-expanded={recallOpen}
          onClick={() => setRecallOpen((v) => !v)}
        >
          {recallOpen ? T('收起参考解释') : T('查看参考解释')}
        </button>
        {recallOpen && (
          <p className="recall-answer">
            {T(
              '交叉注意力用解码器当前层的隐藏状态生成 Q，用编码器输出生成 K、V，所以 S 是 [目标长度, 源句长度]，Softmax 沿源句这一维逐行归一化，O 的行数等于目标长度。源句在解码前整句已知，不需要因果 Mask，只屏蔽源句里的 PAD；防止偷看目标句后文的，是解码器里另一层带因果 Mask 的自注意力。改源句的一个 token 会改变 K、V 的一行，影响每个目标位置；改一个目标位置只改变它自己的 Q 和输出。生成时编码器输出不变，交叉注意力的 K、V 只需算一次。',
            )}
          </p>
        )}
      </section>

      <details className="details-panel">
        <summary>
          <span>{T('交叉注意力：常见误区与来源')}</span>
          <span className="summary-hint">{T('简化假设 · 常见误区 · 参考文献')}</span>
        </summary>
        <div className="details-body">
          <p>
            {T(
              '单头、忽略 batch 与偏置；源句 3 个 token（可补 1 个 PAD），目标 2 个位置，二维隐藏状态是教学数字。编码器与解码器内部的其他层（自注意力、FFN、LayerNorm）没有画出，这里只放大解码器 Block 中间那一层交叉注意力。',
            )}
          </p>
          <ul>
            {crossMyths.map((myth) => (
              <li key={myth}>
                <Rich text={myth} />
              </li>
            ))}
          </ul>
          <ul>
            {crossSources.map((item) => (
              <li key={item.title}>
                <a href={item.url} target="_blank" rel="noreferrer">
                  {item.title} ↗
                </a>
              </li>
            ))}
          </ul>
          <p className="subtle">
            {T(
              '来源核对日期：2026-12-08，对照原书中英文版第 9.9 节与原论文 §3.2.3。英文版把例子换成英译法，德文页面用英译德；数值相同，只是位置标签不同。',
            )}
          </p>
        </div>
      </details>
    </>
  );
}
