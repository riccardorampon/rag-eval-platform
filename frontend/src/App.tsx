import { useQuery } from "@tanstack/react-query";

// Mirrors the API's Health model; replaced by generated types once `task gen:api` exists (B7).
type Health = { db: string };

async function fetchHealth(): Promise<Health> {
	const res = await fetch("/api/health");
	// 200 and 503 carry the JSON body; anything else is a proxy error page (API down).
	if (res.status !== 200 && res.status !== 503) {
		throw new Error(`API unreachable (HTTP ${res.status})`);
	}
	return res.json();
}

export default function App() {
	const { data, error, isPending } = useQuery({
		queryKey: ["health"],
		queryFn: fetchHealth,
		retry: false,
		refetchInterval: 5000,
	});

	if (isPending) return <p>Loading…</p>;

	return (
		<main>
			<h1>rag-eval</h1>
			<p>
				<strong>API</strong>: {error ? error.message : "ok"}
			</p>
			<p>
				<strong>DB</strong>: {error ? "—" : data?.db}
			</p>
		</main>
	);
}
