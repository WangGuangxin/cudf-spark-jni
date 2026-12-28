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

#include "definitions.hpp"
#include "murmur_hash.cuh"
#include "nvtx_ranges.hpp"

#include <cudf_spark/murmur_hash.hpp>

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/lists/lists_column_device_view.cuh>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_device_view.cuh>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/std/functional>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/tabulate.h>

#include <algorithm>
#include <cstdint>

namespace cudf_spark_jni {

namespace {

constexpr int MAX_MURMUR_NESTING_DEPTH = 16;

template <typename Type>
__device__ Type floor_mod_positive_divisor(Type x, Type y)
  requires(cuda::std::is_integral_v<Type> and cuda::std::is_signed_v<Type>)
{
  auto const remainder = x % y;
  return remainder < 0 ? remainder + y : remainder;
}

int check_hash_compatibility_and_depth(cudf::column_view const& c)
{
  if (c.type().id() == cudf::type_id::LIST) {
    auto const list_col = cudf::lists_column_view(c);
    JNI_EXPECTS(list_col.child().type().id() != cudf::type_id::STRUCT,
                "Cannot compute hash of a table with a LIST of STRUCT columns.");
    return 1 + check_hash_compatibility_and_depth(list_col.child());
  }
  if (c.type().id() == cudf::type_id::STRUCT) {
    int max_child = 0;
    for (auto child = c.child_begin(); child != c.child_end(); ++child) {
      max_child = std::max(max_child, check_hash_compatibility_and_depth(*child));
    }
    return 1 + max_child;
  }
  return 1;
}

int check_hash_compatibility(cudf::table_view const& input)
{
  int max_depth = 0;
  for (cudf::column_view const& c : input) {
    int const depth = check_hash_compatibility_and_depth(c);
    JNI_EXPECTS(depth <= MAX_MURMUR_NESTING_DEPTH,
                "Input column nesting exceeds maximum supported Murmur3 stack depth.");
    max_depth = std::max(max_depth, depth);
  }
  return max_depth;
}

enum class fast_murmur_col_kind : uint8_t {
  NONE  = 0,
  B4    = 1,
  DEC4  = 2,
  B8    = 3,
  STR32 = 4,
};

struct fast_murmur_col_desc {
  void const* data;
  int32_t const* offsets;
  cudf::bitmask_type const* null_mask;
  cudf::size_type offset;
  fast_murmur_col_kind kind;
};

fast_murmur_col_kind classify_fast_murmur_col(cudf::column_view const& col, bool allow_string)
{
  switch (col.type().id()) {
    case cudf::type_id::INT32:
    case cudf::type_id::UINT32:
    case cudf::type_id::TIMESTAMP_DAYS: return fast_murmur_col_kind::B4;
    case cudf::type_id::DECIMAL32: return fast_murmur_col_kind::DEC4;
    case cudf::type_id::INT64:
    case cudf::type_id::UINT64:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS: return fast_murmur_col_kind::B8;
    case cudf::type_id::STRING: {
      if (!allow_string || col.num_children() == 0) { return fast_murmur_col_kind::NONE; }
      auto const offsets = cudf::strings_column_view{col}.offsets();
      return (offsets.type().id() == cudf::type_id::INT32) ? fast_murmur_col_kind::STR32
                                                           : fast_murmur_col_kind::NONE;
    }
    default: return fast_murmur_col_kind::NONE;
  }
}

fast_murmur_col_desc make_fast_murmur_desc(cudf::column_view const& col,
                                           fast_murmur_col_kind kind,
                                           cuda::stream_ref stream)
{
  auto const* mask = col.has_nulls() ? col.null_mask() : nullptr;
  if (kind == fast_murmur_col_kind::STR32) {
    cudf::strings_column_view const scv{col};
    return fast_murmur_col_desc{scv.chars_begin(stream),
                                scv.offsets().data<int32_t>() + col.offset(),
                                mask,
                                col.offset(),
                                kind};
  }
  void const* ptr = (kind == fast_murmur_col_kind::B8)
                      ? static_cast<void const*>(col.data<uint64_t>())
                      : static_cast<void const*>(col.data<uint32_t>());
  return fast_murmur_col_desc{ptr, nullptr, mask, col.offset(), kind};
}

__device__ __forceinline__ int32_t hash_fast_col(fast_murmur_col_desc const& c,
                                                 cudf::size_type row,
                                                 int32_t seed)
{
  if (c.null_mask != nullptr && !cudf::bit_is_set(c.null_mask, c.offset + row)) { return seed; }
  auto const u_seed = static_cast<uint32_t>(seed);
  switch (c.kind) {
    case fast_murmur_col_kind::B4: {
      uint32_t const v = static_cast<uint32_t const*>(c.data)[row];
      return MurmurHash3_32<uint32_t>{u_seed}(v);
    }
    case fast_murmur_col_kind::DEC4: {
      int32_t const v = static_cast<int32_t const*>(c.data)[row];
      return MurmurHash3_32<uint64_t>{u_seed}(static_cast<uint64_t>(static_cast<int64_t>(v)));
    }
    case fast_murmur_col_kind::B8: {
      uint64_t const v = static_cast<uint64_t const*>(c.data)[row];
      return MurmurHash3_32<uint64_t>{u_seed}(v);
    }
    case fast_murmur_col_kind::STR32: {
      int32_t const lo = c.offsets[row];
      int32_t const hi = c.offsets[row + 1];
      cudf::string_view const sv(static_cast<char const*>(c.data) + lo, hi - lo);
      return MurmurHash3_32<cudf::string_view>{u_seed}(sv);
    }
    default: return seed;
  }
}

template <int NumCols, typename OutputTransform>
JNI_KERNEL void fast_murmur_hash_kernel(fast_murmur_col_desc c0,
                                        fast_murmur_col_desc c1,
                                        fast_murmur_col_desc c2,
                                        cudf::size_type num_rows,
                                        int32_t seed,
                                        OutputTransform transform,
                                        murmur_hash_value_type* out)
{
  int64_t const tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = tid; row < num_rows; row += stride) {
    auto const r = static_cast<cudf::size_type>(row);
    int32_t h    = hash_fast_col(c0, r, seed);
    if constexpr (NumCols >= 2) { h = hash_fast_col(c1, r, h); }
    if constexpr (NumCols >= 3) { h = hash_fast_col(c2, r, h); }
    out[r] = transform(h);
  }
}

template <typename OutputTransform>
std::unique_ptr<cudf::column> try_fast_murmur_hash(cudf::table_view const& input,
                                                   uint32_t seed,
                                                   OutputTransform transform,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  auto const ncols = input.num_columns();
  if (ncols < 1 || ncols > 3) { return nullptr; }
  bool const allow_string       = (ncols <= 2);
  fast_murmur_col_kind kinds[3] = {
    fast_murmur_col_kind::NONE, fast_murmur_col_kind::NONE, fast_murmur_col_kind::NONE};
  for (cudf::size_type i = 0; i < ncols; ++i) {
    kinds[i] = classify_fast_murmur_col(input.column(i), allow_string);
    if (kinds[i] == fast_murmur_col_kind::NONE) { return nullptr; }
  }
  auto const num_rows = input.num_rows();
  auto output =
    cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                              num_rows,
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  auto* const out_ptr = output->mutable_view().data<murmur_hash_value_type>();
  constexpr int blk   = 256;
  int64_t const needed_blocks =
    (static_cast<int64_t>(num_rows) + (blk * 4 - 1)) / (blk * 4);
  int const grid = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(needed_blocks, 65535)));
  auto const d0  = make_fast_murmur_desc(input.column(0), kinds[0], stream);
  if (ncols == 1) {
    fast_murmur_hash_kernel<1><<<grid, blk, 0, stream.get()>>>(
      d0, d0, d0, num_rows, static_cast<int32_t>(seed), transform, out_ptr);
  } else if (ncols == 2) {
    auto const d1 = make_fast_murmur_desc(input.column(1), kinds[1], stream);
    fast_murmur_hash_kernel<2><<<grid, blk, 0, stream.get()>>>(
      d0, d1, d0, num_rows, static_cast<int32_t>(seed), transform, out_ptr);
  } else {
    auto const d1 = make_fast_murmur_desc(input.column(1), kinds[1], stream);
    auto const d2 = make_fast_murmur_desc(input.column(2), kinds[2], stream);
    fast_murmur_hash_kernel<3><<<grid, blk, 0, stream.get()>>>(
      d0, d1, d2, num_rows, static_cast<int32_t>(seed), transform, out_ptr);
  }
  JNI_CHECK_CUDA(stream.get());
  return output;
}

struct leaf_murmur_hasher {
  bool check_nulls;
  murmur_hash_value_type seed;

  template <typename T>
  __device__ murmur_hash_value_type operator()(cudf::column_device_view const& col,
                                               cudf::size_type row_index) const noexcept
    requires(not cudf::concepts::nested<T> and not cuda::std::is_same_v<T, cudf::dictionary32> and
             cudf::column_device_view::has_element_accessor<T>())
  {
    if (check_nulls && col.is_null(row_index)) { return seed; }
    if constexpr (cuda::std::is_same_v<T, bool>) {
      uint8_t const raw_byte = col.data<uint8_t>()[row_index];
      return MurmurHash3_32<bool>{static_cast<uint32_t>(seed)}(raw_byte != 0);
    } else {
      return MurmurHash3_32<T>{static_cast<uint32_t>(seed)}(col.element<T>(row_index));
    }
  }

  template <typename T>
  __device__ murmur_hash_value_type operator()(cudf::column_device_view const&,
                                               cudf::size_type) const noexcept
    requires(cudf::concepts::nested<T> or cuda::std::is_same_v<T, cudf::dictionary32> or
             not cudf::column_device_view::has_element_accessor<T>())
  {
    JNI_UNREACHABLE("Nested or unsupported type dispatched to leaf_murmur_hasher.");
  }
};

__device__ __forceinline__ murmur_hash_value_type
hash_leaf_range(cudf::column_device_view const& col,
                cudf::size_type begin_idx,
                cudf::size_type end_idx,
                murmur_hash_value_type h) noexcept
{
  if (col.type().id() == cudf::type_id::DICTIONARY32) {
    auto const keys      = col.child(cudf::dictionary_column_view::keys_column_index);
    bool const keys_null = keys.nullable();
    bool const nullable  = col.nullable();
    for (auto i = begin_idx; i < end_idx; ++i) {
      if (nullable && col.is_null(i)) { continue; }
      auto const k_idx = col.element<cudf::dictionary32>(i).value();
      h = cudf::type_dispatcher(keys.type(), leaf_murmur_hasher{keys_null, h}, keys, k_idx);
    }
    return h;
  }
  bool const nullable = col.nullable();
  for (auto i = begin_idx; i < end_idx; ++i) {
    h = cudf::type_dispatcher(col.type(), leaf_murmur_hasher{nullable, h}, col, i);
  }
  return h;
}

struct flat_murmur_row_hasher {
  cudf::table_device_view table;
  murmur_hash_value_type seed;

  __device__ murmur_hash_value_type operator()(cudf::size_type row_index) const noexcept
  {
    murmur_hash_value_type h = seed;
    for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
      h = hash_leaf_range(table.column(c), row_index, row_index + 1, h);
    }
    return h;
  }
};

template <int RemainingDepth>
__device__ murmur_hash_value_type hash_nested_range(cudf::column_device_view const& col,
                                                    cudf::size_type begin_idx,
                                                    cudf::size_type end_idx,
                                                    murmur_hash_value_type h) noexcept
{
  if constexpr (RemainingDepth <= 1) {
    return hash_leaf_range(col, begin_idx, end_idx, h);
  } else {
    auto const type_id = col.type().id();
    if (type_id == cudf::type_id::STRUCT) {
      cudf::structs_column_device_view const sdv{col};
      bool const nullable = col.nullable();
      for (auto i = begin_idx; i < end_idx; ++i) {
        if (nullable && col.is_null(i)) { continue; }
        for (cudf::size_type f = 0; f < col.num_child_columns(); ++f) {
          h = hash_nested_range<RemainingDepth - 1>(sdv.get_sliced_child(f), i, i + 1, h);
        }
      }
      return h;
    }
    if (type_id == cudf::type_id::LIST) {
      cudf::lists_column_device_view const ldv{col};
      auto const child    = ldv.child();
      bool const nullable = col.nullable();
      for (auto i = begin_idx; i < end_idx; ++i) {
        if (nullable && col.is_null(i)) { continue; }
        auto const lo = ldv.offset_at(i);
        auto const hi = ldv.offset_at(i + 1);
        if (hi > lo) { h = hash_nested_range<RemainingDepth - 1>(child, lo, hi, h); }
      }
      return h;
    }
    return hash_leaf_range(col, begin_idx, end_idx, h);
  }
}

template <int MaxDepth>
struct shallow_nested_murmur_row_hasher {
  cudf::table_device_view table;
  murmur_hash_value_type seed;

  __device__ murmur_hash_value_type operator()(cudf::size_type row_index) const noexcept
  {
    murmur_hash_value_type h = seed;
    for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
      h = hash_nested_range<MaxDepth>(table.column(c), row_index, row_index + 1, h);
    }
    return h;
  }
};

struct stack_frame {
  cudf::column_device_view col;
  cudf::size_type idx;
  cudf::size_type end;
  cudf::size_type child_idx;
};

struct deep_nested_murmur_row_hasher {
  cudf::table_device_view table;
  murmur_hash_value_type seed;

  __device__ murmur_hash_value_type operator()(cudf::size_type row_index) const noexcept
  {
    murmur_hash_value_type h = seed;
    cuda::std::optional<stack_frame> stack[MAX_MURMUR_NESTING_DEPTH];

    for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
      int sp = 0;
      stack[sp++].emplace(stack_frame{table.column(c), row_index, row_index + 1, 0});

      while (sp > 0) {
        auto& top = *stack[sp - 1];
        if (top.idx >= top.end) {
          --sp;
          continue;
        }
        auto const type_id = top.col.type().id();
        if (type_id == cudf::type_id::STRUCT) {
          if (top.child_idx == 0 && top.col.nullable() && top.col.is_null(top.idx)) {
            ++top.idx;
            continue;
          }
          if (top.child_idx >= top.col.num_child_columns()) {
            top.child_idx = 0;
            ++top.idx;
            continue;
          }
          auto const f     = top.child_idx++;
          auto const child = cudf::structs_column_device_view{top.col}.get_sliced_child(f);
          stack[sp++].emplace(stack_frame{child, top.idx, top.idx + 1, 0});
        } else if (type_id == cudf::type_id::LIST) {
          auto const cur_idx = top.idx++;
          if (top.col.nullable() && top.col.is_null(cur_idx)) { continue; }
          cudf::lists_column_device_view const ldv{top.col};
          auto const lo = ldv.offset_at(cur_idx);
          auto const hi = ldv.offset_at(cur_idx + 1);
          if (hi > lo) { stack[sp++].emplace(stack_frame{ldv.child(), lo, hi, 0}); }
        } else {
          h = hash_leaf_range(top.col, top.idx, top.end, h);
          --sp;
        }
      }
    }
    return h;
  }
};

template <typename RowHasher, typename OutputTransform>
void launch_general_murmur(RowHasher hasher,
                           OutputTransform transform,
                           cudf::mutable_column_view output_view,
                           cuda::stream_ref stream)
{
  thrust::tabulate(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    output_view.begin<murmur_hash_value_type>(),
    output_view.end<murmur_hash_value_type>(),
    [hasher, transform] __device__(cudf::size_type row) { return transform(hasher(row)); });
}

template <typename OutputTransform>
std::unique_ptr<cudf::column> murmur_hash3_32_impl(cudf::table_view const& input,
                                                   uint32_t seed,
                                                   OutputTransform transform,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  if (input.num_columns() == 0 || input.num_rows() == 0) {
    return cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                                     input.num_rows(),
                                     cudf::mask_state::UNALLOCATED,
                                     stream,
                                     mr);
  }

  if (auto fast_out = try_fast_murmur_hash(input, seed, transform, stream, mr);
      fast_out != nullptr) {
    return fast_out;
  }

  int const max_depth = check_hash_compatibility(input);

  auto const d_table =
    cudf::table_device_view::create(input, stream, cudf::get_current_device_resource_ref());
  auto output =
    cudf::make_numeric_column(cudf::data_type(cudf::type_to_id<murmur_hash_value_type>()),
                              input.num_rows(),
                              cudf::mask_state::UNALLOCATED,
                              stream,
                              mr);
  auto output_view       = output->mutable_view();
  auto const signed_seed = static_cast<murmur_hash_value_type>(seed);
  if (max_depth <= 1) {
    launch_general_murmur(flat_murmur_row_hasher{*d_table, signed_seed},
                          transform,
                          output_view,
                          stream);
  } else if (max_depth <= 3) {
    launch_general_murmur(shallow_nested_murmur_row_hasher<3>{*d_table, signed_seed},
                          transform,
                          output_view,
                          stream);
  } else {
    launch_general_murmur(deep_nested_murmur_row_hasher{*d_table, signed_seed},
                          transform,
                          output_view,
                          stream);
  }

  return output;
}

}  // namespace

std::unique_ptr<cudf::column> murmur_hash3_32(cudf::table_view const& input,
                                              uint32_t seed,
                                              cuda::stream_ref stream,
                                              cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  return murmur_hash3_32_impl(input, seed, cuda::std::identity{}, stream, mr);
}

std::unique_ptr<cudf::column> murmur_hash3_32_pmod(cudf::table_view const& input,
                                                   cudf::size_type num_partitions,
                                                   uint32_t seed,
                                                   cuda::stream_ref stream,
                                                   cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(num_partitions > 0, "Number of partitions must be positive");
  JNI_EXPECTS(input.num_columns() > 0, "Murmur3 hashing requires at least 1 column of input");
  if ((num_partitions & (num_partitions - 1)) == 0) {
    int32_t const mask = num_partitions - 1;
    return murmur_hash3_32_impl(
      input, seed, [mask] __device__(int32_t hash) { return hash & mask; }, stream, mr);
  }
  return murmur_hash3_32_impl(
    input,
    seed,
    [num_partitions] __device__(int32_t hash) {
      return floor_mod_positive_divisor(hash, num_partitions);
    },
    stream,
    mr);
}

}  // namespace cudf_spark_jni
