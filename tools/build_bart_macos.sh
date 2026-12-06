#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
scratch="$(pwd)"
bart_tag='v1.0.01'
bart_commit='381039c424dc7ad7ec7b00b95e20f14ffeb53ed9'
vec_headers="$(xcrun --show-sdk-path)/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/Headers"
parallel_jobs=7

download() {
  local url="$1" filename="$2" sha="$3"
  if [[ ! -f "$filename" ]]; then
    curl --fail --silent --show-error --location "$url" -o "$filename"
  fi
  printf '%s  %s\n' "$sha" "$filename" | shasum -a 256 --check
}

download 'https://www.fftw.org/fftw-3.3.10.tar.gz' \
  'fftw-3.3.10.tar.gz' '56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467'
download 'https://ftp.gnu.org/gnu/make/make-4.4.1.tar.gz' \
  'make-4.4.1.tar.gz' 'dd16fb1d67bfab79a72f5e8390735c49e3e8e70b4945a15ab1f81ddb78658fb3'
download 'https://codeload.github.com/Reference-LAPACK/lapack/tar.gz/refs/tags/v3.12.1' \
  'netlib-lapack-v3.12.1.tar.gz' '2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422'

if [[ ! -x gnumake/bin/make ]]; then
  tar -xzf make-4.4.1.tar.gz
  (
    cd make-4.4.1
    ./configure --prefix="$scratch/gnumake" > ../gnumake-configure.log 2>&1
    /usr/bin/make -j "$parallel_jobs" > ../gnumake-build.log 2>&1
    /usr/bin/make install >> ../gnumake-build.log 2>&1
  )
fi
if [[ ! -f fftw/lib/libfftw3f.a ]]; then
  tar -xzf fftw-3.3.10.tar.gz
  (
    cd fftw-3.3.10
    ./configure --enable-float --disable-shared --enable-static --enable-threads \
      --with-combined-threads --prefix="$scratch/fftw" > ../fftw-configure.log 2>&1
    /usr/bin/make -j "$parallel_jobs" > ../fftw-build.log 2>&1
    /usr/bin/make install >> ../fftw-build.log 2>&1
  )
fi
if [[ ! -d bart/.git ]]; then
  git clone --depth 1 --branch "$bart_tag" https://codeberg.org/mrirecon/bart.git bart
fi
test "$(git -C bart rev-parse HEAD)" = "$bart_commit"
git -C bart diff --exit-code
git -C bart diff --cached --exit-code

tar -xzf netlib-lapack-v3.12.1.tar.gz lapack-3.12.1/LAPACKE
mkdir -p netlib-headers netlib-wrapper-objects
netlib="lapack-3.12.1/LAPACKE"
cp "$netlib/include/lapack.h" "$netlib/include/lapacke_config.h" netlib-headers/
cp bart/src/lapacke/lapacke_mangling.h netlib-headers/
# BART's embedded LAPACKE passes the two Fortran lengths for lsame explicitly.
sed -i '' 's/#define LAPACK_lsame(...) LAPACK_lsame_base(__VA_ARGS__, 1, 1)/#define LAPACK_lsame(...) LAPACK_lsame_base(__VA_ARGS__)/' \
  netlib-headers/lapack.h
wrappers=(cgeqrf cgetrf cgetri cungqr sgesv sgetrf sgetri)
utils=(c_nancheck s_nancheck sge_trans sge_nancheck)
for name in "${wrappers[@]}"; do
  for suffix in '' '_work'; do
    clang -O2 -I netlib-headers -I "$netlib/include" \
      -c "$netlib/src/lapacke_${name}${suffix}.c" \
      -o "netlib-wrapper-objects/lapacke_${name}${suffix}.o"
  done
done
for name in "${utils[@]}"; do
  clang -O2 -I netlib-headers -I "$netlib/include" \
    -c "$netlib/utils/lapacke_${name}.c" -o "netlib-wrapper-objects/lapacke_${name}.o"
done
ar rs liblapacke-extra.a netlib-wrapper-objects/*.o

# Apple Clang uses float for binary32 in the unrelated STL triangle helper.
# Accelerate supplies CBLAS/LAPACK, while the Netlib wrappers provide LAPACKE.
cd bart
../gnumake/bin/make -j "$parallel_jobs" \
  CC=clang CXX=clang++ MACPORTS=0 OMP=0 PNG=0 FFTWTHREADS=0 NOLAPACKE=1 \
  AR_LOCK_NEEDED=0 FFTW_BASE=../fftw LDFLAGS= \
  BLAS_H="-I../netlib-headers -I$vec_headers -I../fftw/include -D_Float32=float" \
  BLAS_L='../liblapacke-extra.a -framework Accelerate' bart > ../bart-build.log 2>&1
./bart version
shasum -a 256 bart
