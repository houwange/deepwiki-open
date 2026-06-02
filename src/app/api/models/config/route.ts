import { proxyGet, corsOptions } from '../../_shared/backendProxy';

export async function GET() {
  return proxyGet('/models/config');
}

export function OPTIONS() {
  return corsOptions('GET');
}
