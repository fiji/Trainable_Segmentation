package trainableSegmentation;

import java.awt.BasicStroke;
import java.io.IOException;
import java.io.ObjectOutputStream;
import java.io.OutputStream;
import java.io.Serializable;

/**
 * Object output stream for example ROI traces. ROIs wider than one pixel hold
 * a {@link BasicStroke}, which is not serializable, so it is written as a
 * {@link SerializableStroke} that turns back into a {@link BasicStroke} when
 * read by a standard {@link java.io.ObjectInputStream}.
 */
class ExamplesOutputStream extends ObjectOutputStream
{
	ExamplesOutputStream( OutputStream out ) throws IOException
	{
		super( out );
		enableReplaceObject( true );
	}

	@Override
	protected Object replaceObject( Object obj )
	{
		return obj instanceof BasicStroke ?
				new SerializableStroke( (BasicStroke) obj ) : obj;
	}

	private static class SerializableStroke implements Serializable
	{
		private static final long serialVersionUID = 1L;

		private final float width;
		private final int cap;
		private final int join;
		private final float miterLimit;
		private final float[] dash;
		private final float dashPhase;

		SerializableStroke( BasicStroke stroke )
		{
			width = stroke.getLineWidth();
			cap = stroke.getEndCap();
			join = stroke.getLineJoin();
			miterLimit = stroke.getMiterLimit();
			dash = stroke.getDashArray();
			dashPhase = stroke.getDashPhase();
		}

		private Object readResolve()
		{
			return new BasicStroke( width, cap, join, miterLimit, dash, dashPhase );
		}
	}
}
