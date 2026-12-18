import { createContext, useContext } from 'react'
import type { Meta } from './types'

export const MetaContext = createContext<Meta | null>(null)

export function useMeta() {
  const meta = useContext(MetaContext)
  if (!meta) throw new Error('Workspace metadata unavailable')
  return meta
}
