import type { Citation } from './types'

const fields: Record<string, string> = {
  c_rate: '倍率',
  cycle_number: '循环次数',
  temperature_C: '温度',
  current_density_mA_g: '电流密度',
  voltage_low_V: '电压下限',
  voltage_high_V: '电压上限',
  sample_state: '样品状态',
}

export function measurementLabels(citation: Citation): string[] {
  const labels: string[] = []
  if (citation.sample_state === 'aged') labels.push('老化样品')
  if (citation.sample_state === 'fresh') labels.push('新鲜样品')
  if (citation.sample_state === 'ambiguous') labels.push('样品状态待核对')
  const missing = new Set(citation.missing_conditions ?? [])
  if (missing.delete('protocol_scope')) labels.push('多组测试条件待区分')
  const names: string[] = []
  if (missing.has('voltage_low_V') && missing.has('voltage_high_V')) {
    names.push('电压范围')
    missing.delete('voltage_low_V')
    missing.delete('voltage_high_V')
  }
  for (const field of missing) {
    if (Object.hasOwn(fields, field)) names.push(fields[field])
  }
  if (names.length) labels.push('缺少' + names.join('、'))
  return labels
}
