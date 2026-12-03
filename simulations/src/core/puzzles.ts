import type { Problem, Value } from './csp.ts'

const digits = [1, 2, 3, 4, 5, 6, 7, 8, 9]
export const cellId = (row: number, col: number) => `R${row + 1}C${col + 1}`
const differs = (left: Value, right: Value) => left !== right

export const sudokuPresets = {
  Easy: '530070000\n600195000\n098000060\n800060003\n400803001\n700020006\n060000280\n000419005\n000080079',
  Hard: '100007090\n030020008\n009600500\n005300900\n010080002\n600004000\n300000010\n040000007\n007000300',
}

export function sudoku(text: string): Problem {
  const cells = text.replace(/\s/g, '')
  if (!/^[0-9.]{81}$/.test(cells)) throw new Error('Enter 81 cells using 1–9 for clues and 0 or . for blanks.')
  const variables = [...cells].map((value, i) => ({
    id: cellId(Math.floor(i / 9), i % 9),
    domain: digits,
    given: value === '0' || value === '.' ? undefined : Number(value),
  }))
  const binary: Problem['binary'][number][] = []
  const box = (i: number) => Math.floor(i / 27) * 3 + Math.floor((i % 9) / 3)
  for (let i = 0; i < 81; i++) {
    for (let j = i + 1; j < 81; j++) {
      if (Math.floor(i / 9) === Math.floor(j / 9) || i % 9 === j % 9 || box(i) === box(j)) {
        binary.push({ left: variables[i].id, right: variables[j].id, accepts: differs })
      }
    }
  }
  return { variables, binary }
}

export const schedulePreset = {
  exams: 'Algorithms: Mon 09:00, Mon 11:00\nDatabases: Mon 09:00, Mon 11:00, Tue 09:00\nNetworks: Mon 11:00, Tue 09:00\nStatistics: Mon 09:00, Tue 09:00\nOperating Systems: Mon 11:00, Tue 09:00',
  conflicts: 'Algorithms, Databases\nAlgorithms, Networks\nDatabases, Statistics\nDatabases, Networks\nNetworks, Operating Systems\nStatistics, Operating Systems',
}

export function scheduling(exams: string, conflicts: string): Problem {
  const rows = (text: string) => text.split('\n').map(line => line.trim()).filter(Boolean)
  const variables = rows(exams).map(line => {
    const colon = line.indexOf(':')
    if (colon <= 0) throw new Error('Write each exam as Exam name: Slot A, Slot B.')
    const id = line.slice(0, colon).trim()
    const domain = line.slice(colon + 1).split(',').map(slot => slot.trim())
    if (!id || domain.some(slot => !slot)) throw new Error('Each exam needs a name and at least one valid slot.')
    return { id, domain }
  })
  if (variables.length > 30 || variables.some(({ domain }) => domain.length > 20)) {
    throw new Error('Use up to 30 exams with up to 20 allowed slots per exam.')
  }
  const binary = rows(conflicts).map(line => {
    const pair = line.split(',').map(name => name.trim())
    if (pair.length !== 2 || pair.some(name => !name)) throw new Error('Write each conflict as Exam A, Exam B.')
    return { left: pair[0], right: pair[1], accepts: differs }
  })
  return { variables, binary }
}
