FROM docker.io/python:3.13-slim

WORKDIR /app

# Runtime shared libraries the slim base does not ship.
# Playwright's bundled driver (driver/node) links against libatomic.so.1; without
# libatomic1 the driver dies at startup and tier 2 (CDP browser fetch) fails with
# "Connection closed while reading from the driver". requirements.txt pins
# playwright as >=1.40.0, so the resolved driver can change on any rebuild.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libatomic1 \
 && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Build-time assertion: fail the build if the Playwright driver cannot resolve
# every shared library, so a base-image or dependency bump cannot silently kill
# the browser tier again (2026-11-28 rebuild -> 1.65.2 -> libatomic.so.1 missing).
RUN node="$(python -c 'import os, playwright; print(os.path.join(os.path.dirname(playwright.__file__), "driver", "node"))')"; \
    echo "Asserting playwright driver: ${node}"; \
    test -f "${node}"; \
    ldd "${node}" | tee /tmp/playwright-driver-ldd.txt; \
    if grep -q "not found" /tmp/playwright-driver-ldd.txt; then \
        echo "ERROR: playwright driver cannot load — unresolved shared library (see ldd output above)."; \
        exit 1; \
    fi; \
    echo "OK: playwright driver resolves all shared libraries."

# Copy application code
COPY server.py reddit_backend.py fallback_cascade.py ./

# Expose MCP Streamable HTTP port
EXPOSE 9200

# Run the MCP Streamable HTTP server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9200"]
