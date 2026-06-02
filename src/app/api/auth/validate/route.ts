import { NextRequest } from 'next/server';
import { proxyPost } from '../../_shared/backendProxy';

export async function POST(request: NextRequest) {
  return proxyPost(request, '/auth/validate');
}
