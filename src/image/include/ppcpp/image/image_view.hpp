#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ppcpp {

/**
 * Non-owning view of an 8-bit BGR image buffer.
 *
 * Supports both tightly packed rows (`stride_bytes = width * 3`) and
 * row-strided buffers such as camera or framework frames. The underlying
 * buffer must stay valid for the duration of the call that consumes it.
 */
class ImageView {
public:
    /**
     * Constructs a view over an 8-bit BGR image buffer.
     *
     * Args:
     *     data: Pointer to the first pixel (BGR order); must not be null.
     *     width: Image width in pixels; must be positive.
     *     height: Image height in pixels; must be positive.
     *     stride_bytes: Bytes between consecutive row starts. If 0 or omitted,
     *         defaults to `width * 3`.
     *
     * Throws:
     *     std::invalid_argument: If `data` is null, width/height are not
     *         positive, or the stride is smaller than `width * 3`.
     */
    ImageView(
        const std::uint8_t* data,
        int width,
        int height,
        int stride_bytes = 0
    )
        : m_data(data),
          m_width(width),
          m_height(height),
          m_stride_bytes(stride_bytes > 0 ? stride_bytes : width * 3) {
        if (m_data == nullptr) {
            throw std::invalid_argument("ImageView data must not be null");
        }

        if (m_width <= 0 || m_height <= 0) {
            throw std::invalid_argument(
                "ImageView width and height must be positive"
            );
        }

        if (m_stride_bytes <= 0 ||
            static_cast<std::size_t>(m_stride_bytes) <
                static_cast<std::size_t>(m_width) * 3) {
            throw std::invalid_argument(
                "ImageView stride must be at least width * 3"
            );
        }
    }

    /** Returns the pointer to the first pixel (BGR). */
    [[nodiscard]]
    const std::uint8_t* data() const noexcept {
        return m_data;
    }

    /** Returns the image width in pixels. */
    [[nodiscard]]
    int width() const noexcept {
        return m_width;
    }

    /** Returns the image height in pixels. */
    [[nodiscard]]
    int height() const noexcept {
        return m_height;
    }

    /** Returns the row stride in bytes. */
    [[nodiscard]]
    int stride_bytes() const noexcept {
        return m_stride_bytes;
    }

private:
    const std::uint8_t* m_data;
    int m_width;
    int m_height;
    int m_stride_bytes;
};

} // namespace ppcpp
