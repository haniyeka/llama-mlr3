# Build and check environment for the llama R package (in code/).
#
# Build (from the repository root); R_VERSION is any rocker/r-ver tag:
#   docker build -t llama-check:4.6.2 .
#   docker build --build-arg R_VERSION=4.5.3 -t llama-check:4.5.3 .
#   docker build --build-arg R_VERSION=devel -t llama-check:devel .
#
# R packages come from the CRAN repository the rocker image is set up with:
#   - newest R release (4.6.2 as of 2026-11): current CRAN, Linux binaries;
#   - older releases (e.g. 4.5.3): a dated CRAN snapshot (binaries) taken
#     just before the next R release, so they always get the same versions;
#   - devel: current CRAN as source packages (slow: everything is compiled).
ARG R_VERSION=4.6.2
FROM rocker/r-ver:${R_VERSION}

# Java (headless JDK) for rJava and RWeka; headers for packages built from
# source (on R-devel every package is: fs needs libuv, stringi uses ICU);
# the -dev packages for the libraries in R's own link flags
# (`R CMD config --ldflags`), which rJava's JRI links against;
# qpdf, pandoc and tidy are used by R CMD check --as-cran.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        default-jdk-headless \
        libbz2-dev \
        libcurl4-openssl-dev \
        libdeflate-dev \
        libicu-dev \
        liblzma-dev \
        libpcre2-dev \
        libssl-dev \
        libuv1-dev \
        libxml2-dev \
        libzstd-dev \
        qpdf \
        pandoc \
        tidy \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/* \
    && R CMD javareconf

WORKDIR /llama

# Dependencies in their own layer: only rebuilt when install_deps.R or
# code/DESCRIPTION change, not on every source change.
# On R-devel the install prints ~10 MB of compiler output, but docker build
# shows only the first 2 MiB of a step, which would hide the error at the
# end. So the output goes to /llama/install_deps.log (kept in the image),
# and only the last line, or on failure the errors, are printed.
COPY install_deps.R ./
COPY code/DESCRIPTION code/DESCRIPTION
RUN Rscript install_deps.R > install_deps.log 2>&1 \
    && tail -n 1 install_deps.log \
    || { grep -B 40 '^ERROR: ' install_deps.log; tail -n 20 install_deps.log; exit 1; }

# Weka add-on for clust.xmeans, used by the cluster examples; it is not part
# of RWeka. WEKA_HOME is writable because Weka writes to it when it starts
# and the checks don't run as root.
ENV WEKA_HOME=/opt/wekafiles
RUN mkdir -p "$WEKA_HOME" \
    && Rscript -e 'RWeka::WPM("refresh-cache"); RWeka::WPM("install-package", "XMeans")' > /dev/null \
    && test -f "$WEKA_HOME/packages/XMeans/XMeans.jar" \
    && chmod -R a+rwX "$WEKA_HOME"

# The package source. code/inst/manual/llama.pdf is a symlink to
# ../../../manual/llama.pdf, so copy its target too.
COPY manual/llama.pdf manual/llama.pdf
COPY code/ code/
