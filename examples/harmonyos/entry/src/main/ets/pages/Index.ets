import triangle from 'libtriangle.so';

// Hands the XComponent's surface to the native renderer.
class SurfaceController extends XComponentController {
  onSurfaceCreated(surfaceId: string): void {
    triangle.surfaceCreated(BigInt(surfaceId));
  }

  onSurfaceChanged(surfaceId: string, rect: SurfaceRect): void {
    triangle.surfaceChanged(rect.surfaceWidth, rect.surfaceHeight);
  }

  onSurfaceDestroyed(surfaceId: string): void {
    triangle.surfaceDestroyed();
  }
}

@Entry
@Component
struct Index {
  @State status: string = '';
  @State report: string = '';
  @State showReport: boolean = true;
  private controller: SurfaceController = new SurfaceController();
  private timer: number = -1;

  aboutToAppear(): void {
    this.report = triangle.getReport();
    this.timer = setInterval(() => {
      this.status = triangle.getStatus();
    }, 500);
  }

  aboutToDisappear(): void {
    clearInterval(this.timer);
  }

  build() {
    Stack({ alignContent: Alignment.TopStart }) {
      XComponent({ type: XComponentType.SURFACE, controller: this.controller })
        .width('100%')
        .height('100%')
        .onTouch((event: TouchEvent) => {
          if (event.touches.length > 0) {
            triangle.touch(vp2px(event.touches[0].x), vp2px(event.touches[0].y));
          }
        })

      Column({ space: 8 }) {
        Text(this.status)
          .fontSize(14)
          .fontColor(Color.White)
        Button(this.showReport ? 'Hide report' : 'Show report')
          .height(32)
          .fontSize(14)
          .onClick(() => {
            this.showReport = !this.showReport;
          })
        if (this.showReport) {
          Scroll() {
            Text(this.report)
              .fontSize(11)
              .fontColor(Color.White)
          }
          .height('40%')
          .backgroundColor('#80000000')
        }
      }
      .alignItems(HorizontalAlign.Start)
      .padding(16)
    }
    .width('100%')
    .height('100%')
  }
}
