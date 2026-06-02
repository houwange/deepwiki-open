import { proxyGet } from '../../_shared/backendProxy';

export async function GET() {
  return proxyGet('/auth/status');
}
