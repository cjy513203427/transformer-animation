import { FitText } from '../../components/FitText';
import { formatNumber as fmt } from '../../math/attention';
import type { CrossResult } from '../../math/cross';
import { SOURCE_WORDS, TARGET_WORDS } from '../../content/cross';
import { T } from '../../i18n';
import '../../styles/cross.css';

const LEFT = 105;
const RIGHT = 415;
const BOX_W = 150;
const vector = (values: number[]) => `[${values.map((value) => fmt(value)).join(', ')}]`;

/**
 * Two streams meet in one attention: source tokens (encoder output) on the left provide K and V,
 * target positions (decoder states) on the right provide Q. Lines go from the observed target
 * position to every source token; from the masking step on, their width is the weight.
 */
export function CrossDiagram({
  result,
  step,
  query,
  onQuery,
}: {
  result: CrossResult;
  step: number;
  query: number;
  onQuery: (query: number) => void;
}) {
  const sources = result.source.map((_, j) => ({
    y: 74 + j * 66,
    word: SOURCE_WORDS[j],
    pad: j >= 3,
    masked: !result.keyMask[j],
  }));
  const targets = TARGET_WORDS.map((word, i) => ({ y: 128 + i * 110, word }));
  const yq = targets[query].y;
  const caption = [
    T('源句的每个 token 提供 K、V；目标的每个位置提供 Q'),
    T('线上数字：t{#0} 的 Q 与各源 token 的 K 的缩放点积', query),
    T('线宽表示权重；没有因果 Mask，被屏蔽的 PAD 权重为 0'),
    T('O[{#0}] = {#1}，进入解码器的残差相加', query, vector(result.output[query])),
    T('O[{#0}] = {#1}，进入解码器的残差相加', query, vector(result.output[query])),
  ][step];

  return (
    <svg
      className="cross-diagram"
      viewBox="0 0 520 380"
      role="group"
      aria-label={T('交叉注意力示意图：目标位置的 Q 读取源句每个 token 的 K 与 V')}
    >
      <FitText
        className="cross-heading"
        x={LEFT}
        y={30}
        textAnchor="middle"
        width={190}
        maxLines={1}
      >
        {T('源句 · 编码器输出')}
      </FitText>
      <FitText
        className="cross-heading"
        x={RIGHT}
        y={30}
        textAnchor="middle"
        width={190}
        maxLines={1}
      >
        {T('目标 · 解码器状态')}
      </FitText>

      {step > 0 &&
        sources.map((source, j) => {
          const p = result.probabilities[query][j];
          const x1 = RIGHT - BOX_W / 2;
          const x2 = LEFT + BOX_W / 2;
          const lx = x2 + 0.2 * (x1 - x2);
          const ly = source.y + 0.2 * (yq - source.y);
          const weighted = step >= 2;
          const label =
            step === 1
              ? fmt(result.scores[query][j])
              : source.masked
                ? '−∞ → 0%'
                : `${(p * 100).toFixed(1)}%`;
          return (
            <g key={j}>
              <line
                className={`cross-line ${source.masked && weighted ? 'cross-line-masked' : ''} ${source.pad && !source.masked && weighted ? 'cross-line-pad' : ''}`}
                x1={x1}
                y1={yq}
                x2={x2}
                y2={source.y}
                strokeWidth={weighted ? (source.masked ? 1.2 : 1.2 + p * 9) : 1.6}
              />
              <text className="cross-label" x={lx} y={ly - 6} textAnchor="middle">
                {label}
              </text>
            </g>
          );
        })}

      {sources.map((source, j) => (
        <g
          key={j}
          className={`cross-node cross-source ${source.pad ? 'cross-pad' : ''} ${source.masked ? 'cross-masked' : ''}`}
        >
          <rect x={LEFT - BOX_W / 2} y={source.y - 22} width={BOX_W} height={44} rx={6} />
          <text className="cross-word" x={LEFT} y={source.y - 3} textAnchor="middle">
            {source.word}
          </text>
          <FitText
            className="cross-sub"
            x={LEFT}
            y={source.y + 14}
            textAnchor="middle"
            width={BOX_W - 12}
            maxLines={1}
          >
            {source.masked ? T('K、V · 已屏蔽') : T('提供 K、V')}
          </FitText>
        </g>
      ))}

      {targets.map((target, i) => (
        <g
          key={i}
          className={`cross-node cross-target ${i === query ? 'active' : ''}`}
          role="button"
          tabIndex={0}
          aria-pressed={i === query}
          aria-label={T('观察目标位置 t{#0}：{#1}', i, target.word)}
          onClick={() => onQuery(i)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              onQuery(i);
            }
          }}
        >
          <rect x={RIGHT - BOX_W / 2} y={target.y - 22} width={BOX_W} height={44} rx={6} />
          <text className="cross-word" x={RIGHT} y={target.y - 3} textAnchor="middle">
            {`t${i} ${target.word}`}
          </text>
          <FitText
            className="cross-sub"
            x={RIGHT}
            y={target.y + 14}
            textAnchor="middle"
            width={BOX_W - 12}
            maxLines={1}
          >
            {i === query ? T('提供 Q · 正在观察') : T('提供 Q')}
          </FitText>
        </g>
      ))}

      <FitText className="cross-caption" x={260} y={358} textAnchor="middle" width={490}>
        {caption}
      </FitText>
    </svg>
  );
}
