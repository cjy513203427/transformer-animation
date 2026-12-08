import { useMemo, useState } from 'react';
import { Segment } from '../../components/Controls';
import { Formula } from '../../components/Formula';
import { Matrix } from '../../components/Matrix';
import { Rich, Tex } from '../../components/Tex';
import { chapterUrl } from '../../content/book';
import { backwardMyths, backwardSources, backwardSteps } from '../../content/backward';
import { formatNumber as fmt } from '../../math/attention';
import {
  attentionBackward,
  BACKWARD_INPUT,
  maxAbsDifference,
  nonzeroRows,
  numericGradients,
  sgdStep,
  TEACHING_PARAMS,
  type ErrorRow,
} from '../../math/backward';
import { BACKWARD_STEP_COUNT, initialBackward, type ExperimentState } from '../../state/experiment';
import { BackwardDiagram } from './BackwardDiagram';
import { LOCALE, T } from '../../i18n';
import { Tx } from '../../i18n/jsx';
import '../../styles/lesson.css';
import '../../styles/multihead.css';
import '../../styles/experiment.css';
import '../../styles/backward.css';

const words = [T('我'), T('喜欢'), T('学习')];
const vector = (values: number[]) => `[${values.map((value) => fmt(value)).join(', ')}]`;
const list = (items: (string | number)[]) => (items.length ? items.join(T('、')) : T('无'));
const tokens = (rows: number[]) => list(rows.map((i) => `t${i}`));
const join = (parts: string[]) => parts.filter(Boolean).join(LOCALE === 'zh' ? '' : ' ');
const small = (x: number) => (x === 0 ? '0' : x.toExponential(1));

type Reach = 'self' | 'visible' | 'all';
const REACH_OPTIONS: { value: Reach; label: string }[] = [
  { value: 'self', label: T('只有它自己') },
  { value: 'visible', label: T('它能看到的那几个 token') },
  { value: 'all', label: T('全部 3 个 token') },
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

export function BackwardLesson({
  state,
  onState,
  onJump,
  playing,
  onTogglePlay,
  reducedMotion,
  onOpenSingleHead,
}: Props) {
  const { step, query, causal, errorRow, eta } = state.backward;
  const hide = !state.view.explanations;
  const [draftRow, setDraftRow] = useState<number>(() => (errorRow === -1 ? 1 : errorRow));
  const [prediction, setPrediction] = useState<Reach | null>(null);
  const [verified, setVerified] = useState(false);
  const [recallOpen, setRecallOpen] = useState(false);

  const r = useMemo(
    () => attentionBackward(BACKWARD_INPUT, TEACHING_PARAMS, causal, errorRow),
    [causal, errorRow],
  );
  const check = useMemo(() => {
    const numeric = numericGradients(BACKWARD_INPUT, TEACHING_PARAMS, causal, errorRow);
    return [
      { name: 'dW_Q', error: maxAbsDifference(r.dWQ, numeric.wq) },
      { name: 'dW_K', error: maxAbsDifference(r.dWK, numeric.wk) },
      { name: 'dW_V', error: maxAbsDifference(r.dWV, numeric.wv) },
      { name: 'dX', error: maxAbsDifference(r.dX, numeric.x) },
    ];
  }, [r, causal, errorRow]);
  const after = useMemo(
    () => attentionBackward(BACKWARD_INPUT, sgdStep(TEACHING_PARAMS, r, eta), causal, errorRow),
    [r, eta, causal, errorRow],
  );
  const maxCheck = Math.max(...check.map((c) => c.error));
  const recomputeError = maxAbsDifference(r.recomputed, r.probabilities);

  const update = (patch: Partial<ExperimentState['backward']>) =>
    onState({ ...state, backward: { ...state.backward, ...patch } });
  const labels = words.map((word, i) => `t${i} ${word}`);
  const p = r.probabilities;
  const rowHasError = r.dO[query].some((x) => x !== 0);
  const visibleKeys = r.masked[query].flatMap((s, j) => (s !== -Infinity ? [j] : []));
  // Queries that may read position `query` (its column of P is not masked).
  const seers = r.masked.flatMap((row, i) => (row[query] !== -Infinity ? [i] : []));
  const valueReaders = seers.filter((i) => p[i][query] > 0 && r.dO[i].some((x) => x !== 0));
  const dSRowSum = r.dS[query].reduce((a, b) => a + b, 0);
  const verdict =
    after.loss < r.loss - 1e-12
      ? T('损失下降了。')
      : after.loss > r.loss + 1e-12
        ? T('损失反而上升：步子太大，越过了低点。')
        : T('损失没有变化。');

  const explanation = [
    join([
      T(
        '前向与单头实验相同：X 是三个词的隐藏状态，W_Q、W_K、W_V 是固定的教学参数，{#0}。为了让这一层有一个能手算的损失，给每行输出配一个目标 Y，损失取 ½‖O − Y‖²，{#1}，L = {#2}。',
        causal ? T('加因果 Mask') : T('不加 Mask，每个位置都能读全部三个词'),
        errorRow === -1 ? T('三行都计入') : T('只有 t{#0} 这一行计入', errorRow),
        fmt(r.loss, 4),
      ),
      rowHasError
        ? T(
            't{#0} 这一行：O = {#1}，Y = {#2}，dO = O − Y = {#3}。',
            query,
            vector(r.output[query]),
            vector(r.target[query]),
            vector(r.dO[query]),
          )
        : T('t{#0} 这一行不在损失里，dO 为 0。', query),
    ]),
    join([
      T(
        'O = PV 有两个输入，梯度也分两路。对 V：dV = Pᵀ dO，第 j 行 = Σᵢ Pᵢⱼ dOᵢ，谁读过 Vⱼ，谁的误差就按权重流回来。t{#0} 的 V 从 {#1} 收到梯度，dV[{#0}] = {#2}。对 P：dP = dO Vᵀ，dPᵢⱼ = dOᵢ · Vⱼ，第 {#0} 行 dP = {#3}。',
        query,
        tokens(valueReaders),
        vector(r.dV[query]),
        vector(r.dP[query]),
      ),
      rowHasError && visibleKeys.length < 3
        ? T('被屏蔽的格子 dP 也有数值，下一步乘上 P = 0 后就没了。')
        : '',
    ]),
    join([
      T(
        'Softmax 把一行分数变成和为 1 的权重，一个分数变大，同行其他权重就变小。所以反向时先求这一行 dP 的加权平均 D[{#0}] = Σⱼ Pⱼ dPⱼ = {#1}，再算 dSⱼ = Pⱼ (dPⱼ − D)：比平均高的分数该升，比平均低的该降。这一行 dS = {#2}，加起来为 {#3}。',
        query,
        fmt(r.D[query]),
        vector(r.dS[query]),
        fmt(dSRowSum),
      ),
      !rowHasError
        ? T('这一行没有误差，dP 与 dS 都是 0。')
        : visibleKeys.length === 1
          ? T(
              't{#0} 只能看自己，权重恒为 1，dP − D 正好是 0：打分怎么变都不影响输出，整行 dS 为 0。',
              query,
            )
          : '',
    ]),
    T(
      'S = QKᵀ/√2，所以 dQ = dS K / √2，dK = dSᵀ Q / √2：缩放因子在反向时原样再乘一次。dQ[{#0}] = Σⱼ dS[{#0}, j] Kⱼ / √2 = {#1}，只用到这一行能看到的 K。dK[{#0}] = Σᵢ dS[i, {#0}] Qᵢ / √2 = {#2}，来自能看到 t{#0} 的 Query：{#3}。',
      query,
      vector(r.dQ[query]),
      vector(r.dK[query]),
      tokens(seers),
    ),
    T(
      'Q = X W_Q，所以 dW_Q = Xᵀ dQ，dW_K、dW_V 同理，每个梯度都和自己的 W 同形 [2, 2]。X 被用了三次，dX 就是三条路径之和：t{#0} 这一行 dX = {#1} + {#2} + {#3} = {#4}。W 是参数，梯度留给优化器；X 是激活，dX 继续传给前一层（残差、LayerNorm、更早的 Block），一直到 Embedding 表。',
      query,
      vector(r.paths.query[query]),
      vector(r.paths.key[query]),
      vector(r.paths.value[query]),
      vector(r.dX[query]),
    ),
    join([
      T(
        '不推公式也能核对：把一个元素加减 h = 10⁻⁶，看损失变了多少。四组梯度与中心差分的最大差为 {#0}。再用 η = {#1} 走一步 SGD：W ← W − η dW，L 从 {#2} 变为 {#3}。',
        small(maxCheck),
        fmt(eta, 2),
        fmt(r.loss, 4),
        fmt(after.loss, 4),
      ),
      verdict,
      T(
        'FlashAttention 的反向不保存 P：前向只给每行存一个 LSE，反向时用 exp(S − LSE) 把 P 重算出来，与原来的 P 最大差 {#0}；D 也直接用 dOᵢ · Oᵢ 算，不需要整行 dP。',
        small(recomputeError),
      ),
    ]),
  ];

  const caption = [
    T('L = {#0}；dO 从损失流回 O', fmt(r.loss, 4)),
    T('dO 分两路：乘 Pᵀ 到 V，乘 Vᵀ 到 P'),
    T('Softmax 逐行反向：dS = P ∘ (dP − D)'),
    T('dS 分两路：乘 K 得 dQ，转置后乘 Q 得 dK'),
    T('三条路汇回 X；dW 留给优化器'),
    T('η = {#0}：L 从 {#1} 变为 {#2}', fmt(eta, 2), fmt(r.loss, 4), fmt(after.loss, 4)),
  ][step];

  const shapeRows: [string, string, string][] = [
    ['O', '[3, 2]', 'dO'],
    ['P', '[3, 3]', 'dP'],
    ['S', '[3, 3]', 'dS'],
    ['Q, K', '[3, 2]', 'dQ, dK'],
    ['V', '[3, 2]', 'dV'],
    ['W_Q, W_K, W_V', '[2, 2]', 'dW_Q, dW_K, dW_V'],
    ['X', '[3, 2]', 'dX'],
  ];
  const shapeCurrent = [[0], [1, 4], [2], [3], [5, 6], [5]][step];

  // Intervention: only one row of O carries error; which rows of V receive gradient?
  const executed = errorRow === -1 ? null : errorRow;
  const draftPending = draftRow !== executed;
  const predictedRows = (reach: Reach, row: number) =>
    reach === 'self'
      ? [row]
      : reach === 'all'
        ? [0, 1, 2]
        : p[row].flatMap((_, j) => (r.masked[row][j] !== -Infinity ? [j] : []));
  const actualV = nonzeroRows(r.dV);
  const correct =
    executed !== null &&
    prediction !== null &&
    predictedRows(prediction, executed).join() === actualV.join();

  function changeMask(next: boolean) {
    setVerified(false);
    setPrediction(null);
    update({ causal: next });
  }
  function verify() {
    update({ errorRow: draftRow as ErrorRow, step: 1 });
    setVerified(true);
  }

  return (
    <>
      <section
        className="lesson-panel backward-panel"
        aria-label={T('反向传播：梯度怎样穿过 Attention')}
      >
        <div className="lesson-panel-heading">
          <div>
            <span className="lesson-eyebrow">{T('原书第 15.9、12.7、21.7 节 · 反向传播')}</span>
            <h2>{T('训练时，梯度怎样从输出流回 Q、K、V 和三个 W？')}</h2>
          </div>
          <span className="lesson-progress">
            {step + 1} / {BACKWARD_STEP_COUNT}
          </span>
        </div>
        <div className="mh-settings">
          <div className="mh-segment" role="group" aria-label={T('屏蔽方式')}>
            <span>{T('屏蔽方式')}</span>
            {[true, false].map((value) => (
              <button
                key={String(value)}
                aria-pressed={causal === value}
                onClick={() => changeMask(value)}
              >
                {value ? T('因果 Mask') : T('不加 Mask')}
              </button>
            ))}
          </div>
          <span className="backward-rows">
            {errorRow === -1 ? T('误差：三行都有') : T('误差：只有 t{#0} 这一行', errorRow)}
          </span>
        </div>
        <div className="lesson-steps" aria-label={T('反向传播步骤')}>
          {backwardSteps.map((item, i) => (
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
              <strong>{T('同一张计算图，倒着走一遍')}</strong>
              <span>{T('红色箭头是梯度的方向')}</span>
            </div>
            <BackwardDiagram step={step} caption={caption} />
            <table className="mh-shapes" aria-label={T('每个梯度都与对应的张量同形')}>
              <thead>
                <tr>
                  <th>{T('张量')}</th>
                  <th>{T('形状')}</th>
                  <th>{T('梯度（同形）')}</th>
                </tr>
              </thead>
              <tbody>
                {shapeRows.map(([name, shape, grad], i) => (
                  <tr key={name} className={shapeCurrent.includes(i) ? 'current' : ''}>
                    <th scope="row">{name}</th>
                    <td>{shape}</td>
                    <td>{grad}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lesson-reading">
            <div className="lesson-reading-top">
              <span>{T('跟着一个位置看')}</span>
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
            <div className="lesson-tokens" role="group" aria-label={T('选择观察位置')}>
              {words.map((word, i) => (
                <button key={word} aria-pressed={query === i} onClick={() => update({ query: i })}>
                  <small>t{i}</small>
                  <strong>{word}</strong>
                  {query === i && <span>{T('正在观察')}</span>}
                </button>
              ))}
            </div>
            <p className="lesson-token-note">
              {T(
                '数值与单头实验的默认例子相同；目标 Y 和平方误差是为了让这一层能单独手算，真实模型的 dO 来自后面各层和最后的交叉熵。',
              )}
            </p>
            <h3>{backwardSteps[step].title}</h3>
            {hide ? (
              <div className="lesson-recall">
                <strong>{T('先自己说一遍')}</strong>
                <p>
                  <Rich text={backwardSteps[step].prompt} />
                </p>
              </div>
            ) : (
              <p className="lesson-explanation">
                <Rich text={explanation[step]} />
              </p>
            )}

            {step === 0 && (
              <div className="backward-matrices">
                <Matrix
                  name="P"
                  data={p}
                  tone="probability"
                  heatmap
                  row={query}
                  rowLabels={labels}
                  columnLabels={labels}
                  axesLabel="Q ↓ K →"
                />
                <Matrix name="O" data={r.output} tone="value" row={query} rowLabels={labels} />
                <Matrix name="Y" data={r.target} row={query} rowLabels={labels} />
                <Matrix name="dO" data={r.dO} tone="value" row={query} rowLabels={labels} />
              </div>
            )}

            {step === 1 && (
              <div className="backward-table-wrap">
                <table className="backward-table" aria-label={T('dV 这一行从哪些 Query 收到梯度')}>
                  <caption>
                    dV[{query}] = Σᵢ P[i, {query}] · dOᵢ
                  </caption>
                  <thead>
                    <tr>
                      <th>Query</th>
                      <th>P[i, {query}] × dOᵢ</th>
                      <th>{T('贡献')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.dO.map((g, i) => {
                      const w = p[i][query];
                      return (
                        <tr key={i} className={w === 0 ? 'lesson-muted-row' : ''}>
                          <th scope="row">
                            {labels[i]}
                            {r.masked[i][query] === -Infinity && <small> {T('看不到它')}</small>}
                          </th>
                          <td>
                            {fmt(w)} × {vector(g)}
                          </td>
                          <td>{vector(g.map((x) => x * w))}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                  <tfoot>
                    <tr>
                      <th scope="row">{T('合计')}</th>
                      <td />
                      <td>{vector(r.dV[query])}</td>
                    </tr>
                  </tfoot>
                </table>
                <div className="backward-matrices">
                  <Matrix
                    name="dP"
                    data={r.dP}
                    tone="probability"
                    row={query}
                    rowLabels={labels}
                    columnLabels={labels}
                    axesLabel="Q ↓ K →"
                  />
                  <Matrix name="dV" data={r.dV} tone="value" row={query} rowLabels={labels} />
                </div>
              </div>
            )}

            {step === 2 && (
              <div className="backward-table-wrap">
                <table className="backward-table" aria-label={T('Softmax 反向：这一行的逐项计算')}>
                  <thead>
                    <tr>
                      <th>Key</th>
                      <th>P</th>
                      <th>dP</th>
                      <th>dP − D</th>
                      <th>dS = P × (dP − D)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {p[query].map((w, j) => (
                      <tr key={j} className={w === 0 ? 'lesson-muted-row' : ''}>
                        <th scope="row">
                          {labels[j]}
                          {r.masked[query][j] === -Infinity && <small> {T('已屏蔽')}</small>}
                        </th>
                        <td>{fmt(w)}</td>
                        <td>{fmt(r.dP[query][j])}</td>
                        <td>{fmt(r.dP[query][j] - r.D[query])}</td>
                        <td>{fmt(r.dS[query][j])}</td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <th scope="row">{T('合计')}</th>
                      <td>{fmt(p[query].reduce((a, b) => a + b, 0))}</td>
                      <td colSpan={2}>
                        D = Σ P·dP = {fmt(r.D[query], 4)}
                        <br />
                        dO · O = {fmt(r.Dfast[query], 4)}
                      </td>
                      <td>{fmt(dSRowSum)}</td>
                    </tr>
                  </tfoot>
                </table>
                <Matrix
                  name="dS"
                  data={r.dS}
                  tone="key"
                  row={query}
                  rowLabels={labels}
                  columnLabels={labels}
                  axesLabel="Q ↓ K →"
                />
              </div>
            )}

            {step === 3 && (
              <div className="backward-table-wrap">
                <table className="backward-table" aria-label={T('dQ 与 dK 的逐项计算')}>
                  <thead>
                    <tr>
                      <th>{T('另一端')}</th>
                      <th>{Tx('dQ[{#0}] 的一项：dS[{#0}, j] × Kⱼ / √2', query)}</th>
                      <th>{Tx('dK[{#0}] 的一项：dS[i, {#0}] × Qᵢ / √2', query)}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {words.map((_, j) => (
                      <tr key={j}>
                        <th scope="row">{labels[j]}</th>
                        <td>
                          {fmt(r.dS[query][j])} × {vector(r.k[j])} →{' '}
                          {vector(r.k[j].map((x) => x * r.dS[query][j] * r.scale))}
                        </td>
                        <td>
                          {fmt(r.dS[j][query])} × {vector(r.q[j])} →{' '}
                          {vector(r.q[j].map((x) => x * r.dS[j][query] * r.scale))}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <th scope="row">{T('合计')}</th>
                      <td>
                        dQ[{query}] = {vector(r.dQ[query])}
                      </td>
                      <td>
                        dK[{query}] = {vector(r.dK[query])}
                      </td>
                    </tr>
                  </tfoot>
                </table>
                <div className="backward-matrices">
                  <Matrix name="dQ" data={r.dQ} tone="query" row={query} rowLabels={labels} />
                  <Matrix name="dK" data={r.dK} tone="key" row={query} rowLabels={labels} />
                </div>
              </div>
            )}

            {step === 4 && (
              <div className="backward-table-wrap">
                <div className="backward-matrices">
                  <Matrix name="dW_Q" data={r.dWQ} tone="query" parameter />
                  <Matrix name="dW_K" data={r.dWK} tone="key" parameter />
                  <Matrix name="dW_V" data={r.dWV} tone="value" parameter />
                  <Matrix name="dX" data={r.dX} row={query} rowLabels={labels} />
                </div>
                <table className="backward-table" aria-label={T('dX 的三条路径')}>
                  <thead>
                    <tr>
                      <th>{T('路径')}</th>
                      <th>{Tx('t{#0} 这一行', query)}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        [<Tex key="q" tex="dQ\,W_Q^\top" />, r.paths.query],
                        [<Tex key="k" tex="dK\,W_K^\top" />, r.paths.key],
                        [<Tex key="v" tex="dV\,W_V^\top" />, r.paths.value],
                      ] as const
                    ).map(([label, m], i) => (
                      <tr key={i}>
                        <th scope="row">{label}</th>
                        <td>{vector(m[query])}</td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <th scope="row">{T('相加得 dX')}</th>
                      <td>{vector(r.dX[query])}</td>
                    </tr>
                  </tfoot>
                </table>
              </div>
            )}

            {step === 5 && (
              <div className="backward-table-wrap">
                <table className="backward-table" aria-label={T('解析梯度与中心差分对照')}>
                  <thead>
                    <tr>
                      <th>{T('梯度')}</th>
                      <th>{T('与中心差分的最大差')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {check.map((c) => (
                      <tr key={c.name}>
                        <th scope="row">{c.name}</th>
                        <td>{small(c.error)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="backward-eta">
                  <div className="range-heading">
                    <label htmlFor="backward-eta">{T('学习率 η')}</label>
                    <output htmlFor="backward-eta">{fmt(eta, 2)}</output>
                  </div>
                  <input
                    id="backward-eta"
                    type="range"
                    min="0"
                    max="2"
                    step="0.1"
                    value={eta}
                    onChange={(e) => update({ eta: Number(e.target.value) })}
                  />
                  <div className="lesson-result" role="status">
                    <span>{T('走一步 SGD 之后')}</span>
                    <strong>
                      L: {fmt(r.loss, 4)} → {fmt(after.loss, 4)}
                    </strong>
                    <small>{verdict}</small>
                  </div>
                </div>
                <table
                  className="backward-table"
                  aria-label={T('FlashAttention 反向：由 LSE 重算 P')}
                >
                  <thead>
                    <tr>
                      <th>{T('行')}</th>
                      <th>LSE</th>
                      <th>{T('重算的 P 与原 P 的最大差')}</th>
                      <th>{T('D：Σ P·dP 与 dO · O')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.logsumexp.map((lse, i) => (
                      <tr key={i}>
                        <th scope="row">{labels[i]}</th>
                        <td>{fmt(lse)}</td>
                        <td>{small(maxAbsDifference([r.recomputed[i]], [p[i]]))}</td>
                        <td>
                          {fmt(r.D[i])} / {fmt(r.Dfast[i])}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="lesson-takeaway">
              <strong>{T('这一步，记住一句话')}</strong>
              <p>
                <Rich
                  text={
                    hide ? T('先自己复述，再点击“显示说明”核对。') : backwardSteps[step].takeaway
                  }
                />
              </p>
            </div>
            <details className="lesson-formula">
              <summary>{T('公式与符号说明')}</summary>
              <Formula
                expression={backwardSteps[step].formula}
                symbols={backwardSteps[step].symbols}
              />
            </details>
            <a
              className="lesson-source"
              href={chapterUrl(backwardSteps[step].chapter[1])}
              target="_blank"
              rel="noreferrer"
            >
              {Tx('对应原书：{#0} ↗', backwardSteps[step].chapter[0])}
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
              disabled={step === BACKWARD_STEP_COUNT - 1}
              onClick={() => onJump(step + 1)}
            >
              {step === BACKWARD_STEP_COUNT - 1
                ? T('已到最后一步')
                : T('下一步：{#0} →', backwardSteps[step + 1].name)}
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
                setDraftRow(1);
                onState({ ...state, backward: initialBackward() });
              }}
            >
              {T('恢复默认示例')}
            </button>
            <button
              className="lesson-text-button"
              aria-label={playing ? T('暂停反向传播演示') : T('播放反向传播演示')}
              onClick={onTogglePlay}
            >
              {playing ? T('Ⅱ 暂停') : T('▶ 自动逐步')}
            </button>
            <label>
              {T('速度')}
              <select
                aria-label={T('反向传播演示速度')}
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

      <section className="experiment-card backward-experiment" aria-label={T('反向传播干预实验')}>
        <div className="card-heading">
          <span className="section-kicker">{T('动手验证')}</span>
          <span className="pill">{T('固定权重')}</span>
        </div>
        <h2>{T('只让一行输出有误差，梯度会流到哪些 token 的 V？')}</h2>
        <p>
          {T(
            '把损失只算在一行上，其余行的 dO 全为 0。先预测哪些位置的 V 会收到梯度，再执行；结果里也会列出 dK 和 dQ 的非零行。当前 Mask 设置见上方。',
          )}
        </p>
        <Segment
          label={T('误差放在哪一行')}
          options={[0, 1, 2]}
          value={draftRow}
          onSelect={(row) => {
            setVerified(false);
            setDraftRow(row);
          }}
          render={(row) => labels[row]}
        />
        <div className="mh-predictions" role="group" aria-label={T('预测哪些 V 会收到梯度')}>
          {REACH_OPTIONS.map((option) => (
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
        <button className="button primary" disabled={!prediction} onClick={verify}>
          {T('验证预测 →')}
        </button>
        <div className="prediction-feedback" role="status">
          {verified && !draftPending && executed !== null ? (
            <>
              {Tx(
                '{#0}dV 非零的行：{#1}；dK 非零的行：{#2}；dQ 非零的行：{#3}。{#4}',
                correct ? T('预测正确。') : T('再对照一次：'),
                tokens(actualV),
                tokens(nonzeroRows(r.dK)),
                tokens(nonzeroRows(r.dQ)),
                causal && executed === 0
                  ? T(
                      ' t0 只能看自己，权重恒为 1，打分怎么变都不影响输出：dQ、dK 全为 0，只有 V 收到梯度。',
                    )
                  : T(
                      ' 误差沿 t{#0} 这一行的权重流回它读到的每个 V；dQ 只出现在 t{#0} 这一行，dK 流向它能看到的那些位置。',
                      executed,
                    ),
              )}
            </>
          ) : draftPending && executed !== null ? (
            T('有待验证的改动；上方仍显示上一次执行的结果。')
          ) : (
            T('选择预测后点击验证。')
          )}
        </div>
        {executed !== null && (
          <button
            className="text-button"
            onClick={() => {
              update({ errorRow: -1 });
              setVerified(false);
            }}
          >
            {T('撤销干预（恢复三行都有误差）')}
          </button>
        )}
      </section>

      <section className="recall-card">
        <div>
          <span className="section-kicker">{T('离开之前 · 试着复述')}</span>
          <h2>{T('不看图，讲清楚梯度怎样从 dO 一路流回 W_Q、W_K、W_V。')}</h2>
          <p>
            {T(
              '再解释：Softmax 的反向为什么要减去加权平均？被屏蔽的格子为什么没有梯度？dX 为什么是三项相加？',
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
              '损失先给出 dO。O = PV，所以 dV = Pᵀ dO、dP = dO Vᵀ：V 的一行只从读过它的 Query 收到梯度。Softmax 的一行权重和为 1，反向时 dS = P ∘ (dP − D)，D 是这一行 dP 的加权平均，所以 dS 每行和为 0；被屏蔽处 P = 0，dS 也为 0。S = QKᵀ/√d，于是 dQ = dS K/√d、dK = dSᵀ Q/√d。最后 dW = Xᵀ·(dQ、dK、dV)，留给优化器更新参数；X 生成了 Q、K、V 三者，dX 是三条路径之和，再传给前一层。推理时没有这一整段。',
            )}
          </p>
        )}
      </section>

      <details className="details-panel">
        <summary>
          <span>{T('反向传播：常见误区与来源')}</span>
          <span className="summary-hint">{T('简化假设 · 常见误区 · 与原书对照 · 参考文献')}</span>
        </summary>
        <div className="details-body">
          <p>
            {T(
              '单头、忽略 batch、偏置与 Dropout；三个 token、二维隐藏状态，W_Q、W_K、W_V 沿用单头实验的教学数字。损失是只针对这一层的平方误差，目标 Y 是固定教学数字；优化器是不带动量的 SGD，只走一步。数值全部在浏览器里用双精度计算，差分步长 h = 10⁻⁶。',
            )}
          </p>
          <ul>
            {backwardMyths.map((myth) => (
              <li key={myth}>
                <Rich text={myth} />
              </li>
            ))}
          </ul>
          <p>
            {T(
              '与原书对照：原书第 15.9 节只画出梯度从输出流回各层的方向，第 12.7 节讲“每次调准一点点”，都没有展开 Attention 内部的梯度；本页按 FlashAttention 论文附录 B.2 的推导补全。中文原版第 21.7.2 节写“反向传播耗时更长”，原论文的结论是：重算让 FLOPs 增加，但读写 HBM 减少，反向仍比标准实现快。中文原版第 15.9.2 节说残差连接让梯度“不会消失”，残差只是多一条直通路径，并不保证梯度不消失或不爆炸。',
            )}
          </p>
          <ul>
            {backwardSources.map((item) => (
              <li key={item.title}>
                <a href={item.url} target="_blank" rel="noreferrer">
                  {item.title} ↗
                </a>
              </li>
            ))}
          </ul>
          <p className="subtle">
            {T('来源核对日期：2026-12-08，对照原书中英文版与两篇 FlashAttention 论文。')}
          </p>
        </div>
      </details>
    </>
  );
}
