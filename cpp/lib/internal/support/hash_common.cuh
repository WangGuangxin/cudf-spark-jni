/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <thrust/execution_policy.h>
#include <thrust/find.h>
#include <thrust/reverse.h>

namespace cudf_spark_jni {

struct java_big_decimal_bytes {
  cuda::std::array<cuda::std::byte, sizeof(__int128_t)> bytes;
  cudf::size_type length;
};

template <typename T>
T __device__ inline normalize_nans(T const& key)
{
  if constexpr (cudf::is_floating_point<T>()) {
    if (cuda::std::isnan(key)) { return cuda::std::numeric_limits<T>::quiet_NaN(); }
  }
  return key;
}

template <typename T>
T __device__ inline normalize_nans_and_zeros(T const& key)
{
  if constexpr (cudf::is_floating_point<T>()) {
    if (key == T{0.0}) { return T{0.0}; }
  }
  return normalize_nans(key);
}

__device__ __inline__ java_big_decimal_bytes to_java_bigdecimal(numeric::decimal128 key)
{
  __int128_t const val               = key.value();
  constexpr cudf::size_type key_size = sizeof(__int128_t);
  auto const data = cuda::std::bit_cast<cuda::std::array<cuda::std::byte, key_size>>(val);

  bool const is_negative           = val < 0;
  cuda::std::byte const zero_value = is_negative ? cuda::std::byte{0xff} : cuda::std::byte{0x00};

  auto const reverse_begin = cuda::std::reverse_iterator(data.end());
  auto const reverse_end   = cuda::std::reverse_iterator(data.begin());
  auto const first_nonzero_byte =
    thrust::find_if_not(thrust::seq,
                        reverse_begin,
                        reverse_end,
                        [zero_value](cuda::std::byte const& v) { return v == zero_value; })
      .base();
  cudf::size_type length = cuda::std::max(
    1, static_cast<cudf::size_type>(cuda::std::distance(data.begin(), first_nonzero_byte)));

  if ((length < key_size) && (is_negative ^ bool(data[length - 1] & cuda::std::byte{0x80}))) {
    ++length;
  }

  cuda::std::array<cuda::std::byte, key_size> big_endian_data{};
  thrust::reverse_copy(thrust::seq, data.begin(), data.begin() + length, big_endian_data.begin());

  return {big_endian_data, length};
}

}  // namespace cudf_spark_jni
