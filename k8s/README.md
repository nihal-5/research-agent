# Kubernetes deployment

Deploys the research-agent MCP server + SearXNG to any K8s cluster
(Docker Desktop, kind, k3d, EKS, GKE, AKS, on-prem). Works the same on
Mac, Windows, and WSL — only the image needs to match the cluster's CPU
architecture.

## 1. Build a multi-arch image

For mixed Mac (arm64) + Windows/WSL (amd64) clusters, build for both
and push to a registry. Example with GHCR:

```bash
export REGISTRY=ghcr.io/<your-gh-user>
docker login ghcr.io                    # one-time
docker buildx create --use --name multi 2>/dev/null || true
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t $REGISTRY/research-agent-mcp:latest \
  --push .
```

Then edit `research-mcp.yaml` and replace `IMAGE_REGISTRY` with
`ghcr.io/<your-gh-user>`.

## 2. Apply manifests

```bash
kubectl apply -f k8s/namespace.yaml

# SearXNG config (regenerate any time you change ../searxng/settings.yml)
kubectl create configmap searxng-config \
  --namespace research-agent \
  --from-file=settings.yml=../searxng/settings.yml \
  --dry-run=client -o yaml | kubectl apply -f -

# Secrets (do NOT commit a filled-in copy)
kubectl create secret generic research-mcp-secrets \
  --namespace research-agent \
  --from-literal=OPENAI_API_KEY="$OPENAI_API_KEY" \
  --from-literal=OPENAI_MODEL="gpt-5.4-mini"

kubectl apply -f k8s/searxng.yaml
kubectl apply -f k8s/research-mcp.yaml
```

## 3. Reach the MCP server from your laptop

Local dev — port-forward:

```bash
kubectl port-forward -n research-agent svc/research-mcp 7100:7100
```

Then register in `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "research": {
      "url": "http://localhost:7100/mcp"
    }
  }
}
```

For shared cluster use, change `research-mcp.yaml`'s Service `type` to
`NodePort` or `LoadBalancer` (or front it with an Ingress) and point the
MCP URL at that endpoint instead.

## 4. Verify

```bash
kubectl -n research-agent get pods
kubectl -n research-agent logs deploy/research-mcp -f
```

The first request loads the BGE-small embedding model from the image
cache (no network), so cold start is ~2 s for the embedder + however
long the LLM takes.
