# Tauray 开发

## 添加新的渲染技术

在 Tauray 中，渲染器被拆分为两个部分：renderer 类和 stage 类。renderer
类会把多个 stage 连接起来，形成最终图像。它还负责负载均衡。

你未必需要添加新的 renderer；对于大多数基于光线追踪的技术（MLT、BDPT
等），通常可以直接为你的类特化 `rt_renderer`。如果这样做，你可以复用
`rt_renderer` 已经处理好的所有后处理和分布式计算能力。其他更特殊、更
新颖的 stage 类型才更可能需要新的 renderer。

不过，你总是需要创建一个新的 stage。创建 stage 时，可以从几个不同的基类中
选择。`stage` 是最通用的基类，应该不会限制你想做的事情。`rt_stage` 更适合
基于光线追踪的方法，它会处理所有场景数据的设置。另外，如果你想做一个基于
相机的光线追踪管线，并渲染到一个矩形图像缓冲区，请继承 `rt_camera_stage`，
它还会处理相机缓冲区和输出图像。可以参考 `feature_stage`，它是一个简单的
用例。

无论如何，请不要试图把新方法作为一个 flag 硬塞进已有 stage。例如，不要把
双向路径追踪实现为 `path_tracer_stage` 的一个 flag。

## 代码风格

Tauray 有非常明确的代码风格，请尽量遵循。我们希望使用 clang-format，但它
目前有一些明显缺失的能力，导致还不能使用。在这些能力实现之前，需要你自己
按正确风格编写代码。

下面的示例应该覆盖大多数情况。如果缺少某种结构，请尽量在源码中找一个已有
示例。始终使用 4 个空格缩进（不要使用 tab），并在 80 列处换行。大多数编辑
器都可以显示指定列的参考线，建议设置一条。

头文件：
```cpp
// 能使用 // 注释时就使用 // 注释，但如果多行注释能让代码更清楚，也可以用。
// 命名空间内容不额外缩进，因为几乎所有东西都在同一个 'tr' 命名空间里。
namespace tr
{

// 自由函数很常见。
unsigned discombobulate();

// 像这样在 80 列处拆行。
void discombobulate_cool_and_good_version(
    int cool,
    const texture& megatexture,
    asdf* good
);

// 短类写成这样。
class basic_thingy
{
// 访问控制符通常按这个顺序写，并且不比类本身多缩进（类似其他标签）。
public:
    // 构造函数和析构函数写在最前面。
    basic_thingy();

    // 请认真考虑拷贝和移动构造函数。如果不确定，就标记为 delete。很多资源
    // 不能拷贝，但可以移动。显式使用 C++ 生成的默认移动/拷贝版本时，写
    // "= default" 也很好。
    basic_thingy(const basic_thingy& other) = delete;
    basic_thingy(basic_thingy&& other);

    // 如果类有虚成员，就写虚析构函数。如果不需要做任何事，"= default" 即可。
    virtual ~basic_thingy() = default;

    // 其他函数写在这里，按主题排序。遵守 const-correctness（如果函数不修改
    // 这个类，就标记为 const）。
    void do_thing(int arg) const;

    // 很长的成员函数声明也像自由函数一样拆行。
    virtual void calculate_lots_of_super_cool_very_long_this_that_go_too_long(
        int arg1,
        int arg2,
        int arg3
    ) = 0;

protected:
    // protected 通常用于提供子类可能需要的、与类相关的辅助函数。
    void perform_internal_mangling();

private:
    // 成员不要使用 m_ 等前缀。像普通人一样命名即可。在声明处给默认值而不在
    // 构造函数中设置是可以的，特别是指针（最好先设为 nullptr）。
    int member = 0;
};

// 继承写成这样。
class thingy: public basic_thingy
{
public:
    // 被覆盖的虚函数要标记为 override。
    void calculate_lots_of_super_cool_very_long_this_that_go_too_long(
        int arg1,
        int arg2,
        int arg3
    ) override;
};

// 很少见但技术上可能出现的情况：继承列表需要拆开。
class very_complicated_super_important_cool_thingy_yes_totally_cool_name_yeah
:   public basic_thingy,
    public another_thingy
{
private:
    // 像注释参数一样注释 map 的 key 和 item，这能让读者更清楚。其他容器也
    // 可以这样做，但通常没必要。
    std::map<std::string /* name */, int /* price */> products;

    // 这里不需要说明字符串是什么，因为 vector 的名字已经表明它们是名字。
    std::vector<std::string> all_names;
};

// 当 class 版本只会是一堆 get()/set()，而隐藏成员没有意义时，使用 struct。
// struct 中也可以有构造函数、析构函数和成员函数（但不一定需要）。
struct i_have_nothing_to_hide
{
    i_have_nothing_to_hide();

    int credit_card_number[16];
    int three_digits_on_the_back[3];
    std::time_t expiration_date;
};

}
```

源文件：
```cpp
#include "my_header.hh"

namespace
{
// 只在这个文件内部使用的函数（或类）写在匿名命名空间里。这是一种优化手段，
// 也是避免“命名空间污染”的好习惯。

// 这里可以使用 using namespace，因为它不会泄漏到这个命名空间作用域之外，
// 也能让你不用一直记着所有东西都在 tr 命名空间里。
using namespace tr;
}

// 我们不在每个名字前写 tr::，而是也在命名空间中实现。这里同样不缩进。
namespace tr
{

void discombobulate()
{
    // 无限循环写成这样。
    for(;;)
    {
    }

    // 尽量使用“新式”范围 for 语法。如果类型很复杂或者你想偷点懒，这里用
    // "auto" 可以；如果类型短且能让代码更清楚，优先写出实际类型。
    for(auto& p: container)
    {
    }

    // 老式 for 循环也可以。（迭代器也很好，但因为有范围 for，你通常不太需要
    // 经常使用它们。）
    for(int i = 0; i < 100; ++i)
    {
    }

    // 80 列放不下时，多行 for 循环写成这样：
    for(
        int thing = 0;
        thing < 129849384;
        thing += rand()%2
    ){
    }

    // 只有在 for 循环不合适时才使用 while 循环。
    while(condition)
    {
    }

    // 当行为取决于 enum 值或非常有限的一组数字时，使用 switch。
    int a = rand();
    switch(a % 4)
    {
    // 和其他标签一样，case 不额外缩进。
    case 0:
        do_a();
        break;
    case 1:
        do_b();
        break;
    default:
        break;
    }

    std::string id = get_id();

    // 通常，if 条件建议使用大括号。如果 if 没有 else 且能放在单行里，可以省略。
    if(id == "cool") do_a();

    if(id == "what")
    {
        do_a();
    }
    else if(id == "yes")
    {
        do_b();
    }
    else
    {
        do_a();
        do_b();
    }

    // 很长的 if 条件像这样拆行。
    if(
        (id == "no" || a == 3) &&
        can_i_get_permission_to_do_this_please(a) &&
        pretty_please()
    ){
    }

    // 函数调用拆成多行时写成这样。
    discombobulate_cool_and_good_version(
        ((a + 1) * 100) << 10,
        get_megatexture(),
        120314858
    );

    return 4;
}

// 函数定义中的参数拆行方式和声明相同。
void tr::thingy::calculate_lots_of_super_cool_very_long_this_that_go_too_long(
    int arg1,
    int arg2,
    int arg3
){
}

// 构造函数初始化列表像这样拆行。
tr::i_have_nothing_to_hide::i_have_nothing_to_hide()
:   credit_card_number({0}),
    three_digits_on_the_back({1,2,3})
    expiration_date(time(nullptr))
{
}

}
```

## 已知伪影

下面列出了一些已知渲染伪影，并在已知时给出解释。这个列表的目的是节省以后
有人决定处理这些伪影时的时间。

* 凹边附近出现偏暗/偏亮的条带
  * 由 `traceRayEXT` 的 `Tmin` 参数造成，该参数会按给定距离偏移光线以避免
    自相交。因此，光线也可能越过真正的下一个交点，这经常发生在凹边上。
* 封闭体积内部漏光
  * 由凹边问题造成，体积角落里的阴影光线会跨出封闭体积。随后从角落漏入的
    光会在路径追踪中继续传播。
* Fireflies（亮点噪声）
  * 低概率但高贡献的事件会造成 fireflies。换句话说，重要性采样和实际的光照
    响应严重不匹配。
  * 另一个可能原因是启用了 Russian roulette。
* NaN 值
  * 最可能是某处发生了除零。请立即修复！

## FAQ

1. `vkm` 是什么？
  - 它是一个自动管理 Vulkan 资源的容器。当资源离开作用域时，不会立刻销毁；
    相反，它会被排队，等到当前帧不再处于 in-flight 状态、GPU 不可能再使用
    该资源时才销毁。所有需要释放的 Vulkan 资源（`vkDestroy*`、`vkFree*`）
    都应该使用它。
