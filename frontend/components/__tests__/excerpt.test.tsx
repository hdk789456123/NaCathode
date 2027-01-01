import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MaterialsDialog } from '@/components/MaterialsDialog'
import { requestJson } from '@/lib/api/client'

vi.mock('@/lib/api/client', () => ({ requestJson: vi.fn() }))

afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

function submit() {
  render(<MaterialsDialog open onClose={() => {}} />)
  fireEvent.click(screen.getByText('短文本抽取'))
  expect(requestJson).not.toHaveBeenCalled()
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'NFM delivered 90 mAh/g.' } })
  fireEvent.click(screen.getByText('提交片段并抽取'))
}

describe('Short text measurement tool', () => {
  it('only sends the selected metric and excerpt on submit and clears stale results', async () => {
    vi.mocked(requestJson).mockResolvedValue({ measurements: [{
      material_mention: 'NFM', property: 'specific_capacity', value: 90, unit: 'mAh/g',
      c_rate: null, cycle_number: 0,
    }] })
    submit()
    expect(await screen.findByText(/NFM · 比容量 90/)).toBeTruthy()
    expect(screen.getByText(/倍率 未标注 · 循环次数 0/)).toBeTruthy()
    expect(requestJson).toHaveBeenCalledTimes(1)
    expect(requestJson).toHaveBeenCalledWith('/tasks/extract-text', expect.objectContaining({
      body: JSON.stringify({ property: 'specific_capacity', excerpt: 'NFM delivered 90 mAh/g.' }),
    }))
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'capacity_retention' } })
    expect(screen.queryByText(/NFM · 比容量 90/)).toBeNull()
  })

  it('distinguishes an offline deployment from an empty answer', async () => {
    vi.mocked(requestJson).mockRejectedValueOnce(new Error('模型未部署'))
    submit()
    expect((await screen.findByRole('alert')).textContent).toBe('模型未部署')
    expect(requestJson).toHaveBeenCalledTimes(1)
    vi.mocked(requestJson).mockResolvedValueOnce({ measurements: [] })
    fireEvent.click(screen.getByText('提交片段并抽取'))
    expect(await screen.findByText('模型未提取到所选指标。')).toBeTruthy()
  })
})
